/// 시뮬레이션 파티클 상태.
///
/// positions/velocities는 flat row-major f32:
///   pos_history[frame][i * dim + d] = 파티클 i의 d 차원 위치
///
/// 링 버퍼(ring buffer)로 seq_len개의 과거 프레임을 유지.
/// head는 가장 최근 프레임의 인덱스.
pub struct SimulationState {
    /// shape: [seq_len][n_particles * dim]
    pub pos_history: Vec<Vec<f32>>,
    /// 가장 최근 프레임의 인덱스 (0..seq_len)
    pub head: usize,
    pub seq_len: usize,
    pub n_particles: usize,
    pub dim: usize,
    pub dt: f32,
}

impl SimulationState {
    /// initial_positions로 seq_len개의 프레임을 모두 초기화 (초기 속도 = 0).
    pub fn new(
        initial_positions: Vec<f32>,
        n_particles: usize,
        dim: usize,
        dt: f32,
        seq_len: usize,
    ) -> Self {
        assert_eq!(initial_positions.len(), n_particles * dim);
        assert!(seq_len >= 2, "seq_len must be >= 2");
        let pos_history = vec![initial_positions; seq_len];
        SimulationState {
            pos_history,
            head: seq_len - 1,
            seq_len,
            n_particles,
            dim,
            dt,
        }
    }

    /// 가장 최근 프레임 (steps_back=0) ~ 가장 오래된 프레임 (steps_back=seq_len-1).
    pub fn position_at(&self, steps_back: usize) -> &[f32] {
        let idx = (self.head + self.seq_len - steps_back) % self.seq_len;
        &self.pos_history[idx]
    }

    /// 현재 위치 (steps_back=0).
    pub fn current_positions(&self) -> &[f32] {
        self.position_at(0)
    }

    /// wasm-bindgen용: 현재 위치 배열의 포인터 반환.
    pub fn current_positions_ptr(&self) -> *const f32 {
        self.current_positions().as_ptr()
    }

    /// head를 전진시키고 새 프레임을 링 버퍼에 기록.
    pub fn push_positions(&mut self, new_positions: Vec<f32>) {
        assert_eq!(new_positions.len(), self.n_particles * self.dim);
        self.head = (self.head + 1) % self.seq_len;
        self.pos_history[self.head] = new_positions;
    }

    /// semi-implicit Euler 적분: v_t = curr - prev, v_new = v_t + a*dt, x_new = curr + v_new*dt.
    /// 새 위치 벡터를 반환 (링 버퍼에 직접 기록하지 않음 — 호출자가 push_positions).
    pub fn compute_next_positions(&self, accelerations: &[f32]) -> Vec<f32> {
        assert_eq!(accelerations.len(), self.n_particles * self.dim);
        let curr = self.current_positions();
        let prev = self.position_at(1);
        let total = self.n_particles * self.dim;
        let mut next = Vec::with_capacity(total);
        for i in 0..total {
            let velocity = curr[i] - prev[i];
            let new_vel = velocity + accelerations[i] * self.dt;
            next.push(curr[i] + new_vel * self.dt);
        }
        next
    }

    /// 반경 r 이내의 이웃 쌍을 브루트포스 O(N²)로 탐색.
    /// N ≤ 500 에서 충분히 빠름 (~125K 비교).
    /// 반환: (senders, receivers) — 각각 길이 E.
    pub fn build_radius_graph(&self, radius: f32) -> (Vec<usize>, Vec<usize>) {
        let positions = self.current_positions();
        let r2 = radius * radius;
        let mut senders = Vec::new();
        let mut receivers = Vec::new();

        for i in 0..self.n_particles {
            for j in 0..self.n_particles {
                if i == j {
                    continue;
                }
                let mut dist2 = 0.0f32;
                for d in 0..self.dim {
                    let diff = positions[j * self.dim + d] - positions[i * self.dim + d];
                    dist2 += diff * diff;
                }
                if dist2 <= r2 {
                    senders.push(i);
                    receivers.push(j);
                }
            }
        }
        (senders, receivers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_state(n: usize, dim: usize, seq_len: usize) -> SimulationState {
        let pos = vec![0.0f32; n * dim];
        SimulationState::new(pos, n, dim, 0.01, seq_len)
    }

    #[test]
    fn test_new_all_frames_identical() {
        let initial = vec![1.0, 2.0, 3.0]; // N=1, dim=3
        let state = SimulationState::new(initial.clone(), 1, 3, 0.01, 6);
        for k in 0..6 {
            assert_eq!(state.position_at(k), initial.as_slice());
        }
    }

    #[test]
    fn test_push_and_position_at() {
        let mut state = make_state(1, 1, 3); // seq_len=3
        // history: [0, 0, 0], head=2
        state.push_positions(vec![1.0]);
        // history: [0, 0, 1], head=0 -> position_at(0)=1, position_at(1)=0, position_at(2)=0
        assert_eq!(state.current_positions(), &[1.0]);
        assert_eq!(state.position_at(1), &[0.0]);
        assert_eq!(state.position_at(2), &[0.0]);

        state.push_positions(vec![2.0]);
        assert_eq!(state.current_positions(), &[2.0]);
        assert_eq!(state.position_at(1), &[1.0]);
        assert_eq!(state.position_at(2), &[0.0]);
    }

    #[test]
    fn test_compute_next_positions_1d() {
        // x=0, prev=0, a=1, dt=1 → v=0+1=1, x_new=0+1=1
        let state = SimulationState::new(vec![0.0], 1, 1, 1.0, 2);
        let next = state.compute_next_positions(&[1.0]);
        assert!((next[0] - 1.0).abs() < 1e-6, "got {}", next[0]);
    }

    #[test]
    fn test_compute_next_positions_with_velocity() {
        // curr=2, prev=1 → v=1, a=0, dt=0.5 → v_new=1, x_new=2+0.5=2.5
        let mut state = SimulationState::new(vec![1.0], 1, 1, 0.5, 2);
        state.push_positions(vec![2.0]);
        let next = state.compute_next_positions(&[0.0]);
        assert!((next[0] - 2.5).abs() < 1e-6, "got {}", next[0]);
    }

    #[test]
    fn test_radius_graph_finds_neighbors() {
        // 두 파티클 (0,0), (0.1,0): radius=0.2 → 서로 이웃
        let mut state = make_state(2, 2, 2);
        state.pos_history[state.head] = vec![0.0, 0.0, 0.1, 0.0];
        let (s, r) = state.build_radius_graph(0.2);
        assert_eq!(s.len(), 2); // 양방향
    }

    #[test]
    fn test_radius_graph_excludes_distant() {
        let mut state = make_state(2, 2, 2);
        state.pos_history[state.head] = vec![0.0, 0.0, 1.0, 0.0];
        let (s, _) = state.build_radius_graph(0.05);
        assert_eq!(s.len(), 0);
    }

    #[test]
    fn test_ring_buffer_wraps_correctly() {
        let mut state = make_state(1, 1, 3);
        // push 3번 이상 돌아야 링이 올바르게 감김
        for i in 1..=10 {
            state.push_positions(vec![i as f32]);
            assert_eq!(state.current_positions(), &[i as f32]);
            if i >= 2 {
                assert_eq!(state.position_at(1), &[(i - 1) as f32]);
            }
        }
    }
}
