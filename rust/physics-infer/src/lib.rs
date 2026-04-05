mod config;
mod state;

use wasm_bindgen::prelude::*;

use crate::config::PhysicsConfig;
use crate::state::SimulationState;

/// GNS 물리 시뮬레이션 엔진 (WASM 공개 인터페이스).
///
/// ONNX 추론은 JS 측 onnxruntime-web이 담당.
/// Rust는 feature 계산 + semi-implicit Euler 적분만 수행.
///
/// 스텝 흐름:
///   1. prepare_step()          → n_edges 반환, 반경 그래프 캐싱
///   2. get_node_features()     → Float32Array (N × node_feat_dim)
///   3. get_edge_index_i32()    → Int32Array  [senders…, receivers…] (2×E)
///   4. get_edge_features()     → Float32Array (E × edge_feat_dim)
///   5. JS: ort 추론            → normalized accelerations Float32Array (N × dim)
///   6. step_with_acc(norm_acc) → 역정규화 + Euler 적분 + 히스토리 갱신
#[wasm_bindgen]
pub struct PhysicsEngine {
    sim_state: SimulationState,
    config: PhysicsConfig,
    particle_types: Vec<u32>,
    cached_senders: Vec<usize>,
    cached_receivers: Vec<usize>,
}

#[wasm_bindgen]
impl PhysicsEngine {
    /// 새 PhysicsEngine을 생성한다.
    ///
    /// Args:
    ///   config_json_bytes:  model_config.json 바이트
    ///   initial_positions:  flat f32, 길이 N * dim
    ///   particle_types:     flat u32, 길이 N
    #[wasm_bindgen(constructor)]
    pub fn new(
        config_json_bytes: &[u8],
        initial_positions: &[f32],
        particle_types: &[u32],
    ) -> Result<PhysicsEngine, JsValue> {
        let cfg = PhysicsConfig::from_json(config_json_bytes)
            .map_err(|e| JsValue::from_str(&format!("Config parse error: {e}")))?;

        let n_particles = initial_positions.len() / cfg.dim;
        debug_assert_eq!(particle_types.len(), n_particles);

        let sim_state = SimulationState::new(
            initial_positions.to_vec(),
            n_particles,
            cfg.dim,
            cfg.dt,
            cfg.seq_len,
        );

        Ok(PhysicsEngine {
            sim_state,
            config: cfg,
            particle_types: particle_types.to_vec(),
            cached_senders: Vec::new(),
            cached_receivers: Vec::new(),
        })
    }

    /// 반경 그래프를 구성하고 senders/receivers를 캐싱한다.
    /// 반환값: n_edges (엣지 수)
    /// get_node_features / get_edge_index_i32 / get_edge_features 호출 전에 먼저 실행해야 함.
    pub fn prepare_step(&mut self) -> usize {
        let (s, r) = self.sim_state.build_radius_graph(self.config.connectivity_radius);
        self.cached_senders = s;
        self.cached_receivers = r;
        self.cached_senders.len()
    }

    /// 노드 피처 반환: Float32Array, shape (N, node_feat_dim).
    pub fn get_node_features(&self) -> Vec<f32> {
        self.compute_node_features()
    }

    /// 엣지 인덱스 반환: Int32Array, layout [senders…, receivers…], shape (2, E).
    /// JS에서 BigInt64Array로 변환 필요 (ONNX edge_index는 int64).
    pub fn get_edge_index_i32(&self) -> Vec<i32> {
        let n_edges = self.cached_senders.len();
        let mut edge_index = Vec::with_capacity(2 * n_edges);
        edge_index.extend(self.cached_senders.iter().map(|&s| s as i32));
        edge_index.extend(self.cached_receivers.iter().map(|&r| r as i32));
        edge_index
    }

    /// 엣지 피처 반환: Float32Array, shape (E, edge_feat_dim).
    pub fn get_edge_features(&self) -> Vec<f32> {
        let senders = &self.cached_senders;
        let receivers = &self.cached_receivers;
        self.compute_edge_features_raw(senders, receivers)
    }

    /// 정규화된 가속도를 받아 역정규화 + Euler 적분 + 히스토리 갱신.
    /// normalized_acc: Float32Array, shape (N, dim) — ort 출력 그대로
    pub fn step_with_acc(&mut self, normalized_acc: &[f32]) -> Result<(), JsValue> {
        let acc = self.denormalize_accelerations(normalized_acc);
        let next_positions = self.sim_state.compute_next_positions(&acc);
        self.sim_state.push_positions(next_positions);
        Ok(())
    }

    /// 현재 위치를 Float32Array로 복사해 반환 (N * dim).
    pub fn get_positions_copy(&self) -> Vec<f32> {
        self.sim_state.current_positions().to_vec()
    }

    pub fn get_n_particles(&self) -> usize {
        self.sim_state.n_particles
    }

    pub fn get_dim(&self) -> usize {
        self.sim_state.dim
    }

    pub fn get_connectivity_radius(&self) -> f32 {
        self.config.connectivity_radius
    }
}

// ─── 내부 feature 계산 메서드 ────────────────────────────────────────────────

impl PhysicsEngine {
    fn compute_node_features(&self) -> Vec<f32> {
        compute_node_features_impl(
            &self.config,
            &self.sim_state,
            &self.particle_types,
        )
    }

    fn compute_edge_features_raw(
        &self,
        senders: &[usize],
        receivers: &[usize],
    ) -> Vec<f32> {
        compute_edge_features_impl(&self.config, &self.sim_state, senders, receivers)
    }

    fn denormalize_accelerations(&self, norm_acc: &[f32]) -> Vec<f32> {
        denormalize_impl(&self.config, self.sim_state.n_particles, norm_acc)
    }
}

// ─── 순수 함수 (테스트에서도 재사용) ─────────────────────────────────────────

fn compute_node_features_impl(
    cfg: &PhysicsConfig,
    sim_state: &SimulationState,
    particle_types: &[u32],
) -> Vec<f32> {
    let n = sim_state.n_particles;
    let dim = cfg.dim;
    let n_vel_steps = cfg.seq_len - 1;
    let node_feat_dim = cfg.node_feat_dim();
    let mut features = vec![0.0f32; n * node_feat_dim];
    let curr = sim_state.current_positions();

    for i in 0..n {
        let base = i * node_feat_dim;
        let mut offset = base;

        // (a) 속도 피처 (oldest-first)
        for step in 0..n_vel_steps {
            let pos_new = sim_state.position_at(n_vel_steps - step - 1);
            let pos_old = sim_state.position_at(n_vel_steps - step);
            for d in 0..dim {
                let raw_vel = pos_new[i * dim + d] - pos_old[i * dim + d];
                let nv = (raw_vel - cfg.vel_mean[d]) / cfg.vel_std[d].max(1e-8);
                features[offset] = nv;
                offset += 1;
            }
        }

        // (b) Boundary 거리
        for d in 0..dim {
            let pos_d = curr[i * dim + d];
            let dist_lo = (pos_d - cfg.bounds[d][0]).clamp(0.0, cfg.connectivity_radius);
            let dist_hi = (cfg.bounds[d][1] - pos_d).clamp(0.0, cfg.connectivity_radius);
            features[offset] = dist_lo / cfg.connectivity_radius;
            features[offset + 1] = dist_hi / cfg.connectivity_radius;
            offset += 2;
        }

        // (c) Type embedding
        let ptype = particle_types[i] as usize;
        let embed = &cfg.type_embedding[ptype];
        features[offset..offset + cfg.particle_type_embedding_dim].copy_from_slice(embed);
    }

    features
}

fn compute_edge_features_impl(
    cfg: &PhysicsConfig,
    sim_state: &SimulationState,
    senders: &[usize],
    receivers: &[usize],
) -> Vec<f32> {
    let n_edges = senders.len();
    let curr = sim_state.current_positions();
    let mut edge_features = Vec::with_capacity(n_edges * cfg.edge_feat_dim());
    for e in 0..n_edges {
        let s = senders[e];
        let r = receivers[e];
        let mut dist2 = 0.0f32;
        for d in 0..cfg.dim {
            let disp = curr[r * cfg.dim + d] - curr[s * cfg.dim + d];
            edge_features.push(disp / cfg.connectivity_radius);
            dist2 += disp * disp;
        }
        edge_features.push(dist2.sqrt() / cfg.connectivity_radius);
    }
    edge_features
}

fn denormalize_impl(cfg: &PhysicsConfig, n: usize, norm_acc: &[f32]) -> Vec<f32> {
    let mut acc = Vec::with_capacity(n * cfg.dim);
    for i in 0..n {
        for d in 0..cfg.dim {
            let idx = i * cfg.dim + d;
            acc.push(norm_acc[idx] * cfg.acc_std[d] + cfg.acc_mean[d]);
        }
    }
    acc
}

// ─── テスト ──────────────────────────────────────────────────────────────────

#[cfg(test)]
fn make_test_config(dim: usize, seq_len: usize) -> PhysicsConfig {
    let json = serde_json::json!({
        "dim": dim,
        "seq_len": seq_len,
        "connectivity_radius": 0.3,
        "dt": 0.01,
        "bounds": vec![[0.0f32, 1.0f32]; dim],
        "vel_mean": vec![0.0f32; dim],
        "vel_std": vec![1.0f32; dim],
        "acc_mean": vec![0.0f32; dim],
        "acc_std": vec![1.0f32; dim],
        "type_embedding": vec![vec![0.1f32; 16]; 9],
        "num_particle_types": 9,
        "particle_type_embedding_dim": 16
    })
    .to_string();
    PhysicsConfig::from_json(json.as_bytes()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_state(n: usize, dim: usize, seq_len: usize) -> (PhysicsConfig, SimulationState, Vec<u32>) {
        let cfg = make_test_config(dim, seq_len);
        let pos: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.05).collect();
        let state = SimulationState::new(pos, n, dim, cfg.dt, cfg.seq_len);
        let types = vec![0u32; n];
        (cfg, state, types)
    }

    #[test]
    fn test_node_features_length() {
        let (cfg, state, types) = make_state(5, 3, 6);
        let feats = compute_node_features_impl(&cfg, &state, &types);
        assert_eq!(feats.len(), 5 * 37);
    }

    #[test]
    fn test_edge_features_length() {
        let (cfg, state, _) = make_state(10, 3, 6);
        let (senders, receivers) = state.build_radius_graph(0.3);
        let n_edges = senders.len();
        let feats = compute_edge_features_impl(&cfg, &state, &senders, &receivers);
        assert_eq!(feats.len(), n_edges * 4);
    }

    #[test]
    fn test_denormalize_identity() {
        let (cfg, state, _) = make_state(3, 3, 6);
        let norm = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let acc = denormalize_impl(&cfg, state.n_particles, &norm);
        for (a, b) in acc.iter().zip(norm.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_edge_displacement_direction() {
        let (cfg, mut state, _) = make_state(2, 3, 6);
        state.pos_history[state.head] = vec![0.0, 0.0, 0.0, 0.1, 0.0, 0.0];
        let feats = compute_edge_features_impl(&cfg, &state, &[0], &[1]);
        let expected = 0.1f32 / 0.3;
        assert!((feats[0] - expected).abs() < 1e-5, "got {}", feats[0]);
    }

    #[test]
    fn test_node_features_velocity_ordering() {
        let embed_row: Vec<f32> = vec![0.0f32; 16];
        let embedding: Vec<Vec<f32>> = vec![embed_row; 9];
        let cfg_json = serde_json::json!({
            "dim": 1, "seq_len": 3, "connectivity_radius": 2.0, "dt": 0.01,
            "bounds": [[0.0f32, 10.0f32]],
            "vel_mean": [0.0f32], "vel_std": [1.0f32],
            "acc_mean": [0.0f32], "acc_std": [1.0f32],
            "type_embedding": embedding,
            "num_particle_types": 9, "particle_type_embedding_dim": 16
        }).to_string();
        let cfg = PhysicsConfig::from_json(cfg_json.as_bytes()).unwrap();
        let mut state = SimulationState::new(vec![0.0], 1, 1, 0.01, 3);
        state.push_positions(vec![1.0]);
        state.push_positions(vec![2.0]);
        let types = vec![0u32];
        let feats = compute_node_features_impl(&cfg, &state, &types);
        assert!((feats[0] - 1.0).abs() < 1e-5, "vel[0]={}", feats[0]);
        assert!((feats[1] - 1.0).abs() < 1e-5, "vel[1]={}", feats[1]);
    }
}
