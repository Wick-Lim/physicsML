/// model_config.json 역직렬화 타겟.
/// Python save_model_config()가 저장하는 모든 필드를 포함한다.
#[derive(serde::Deserialize, Clone)]
pub struct PhysicsConfig {
    pub dim: usize,
    pub seq_len: usize,
    pub connectivity_radius: f32,
    pub dt: f32,
    /// [[lo, hi], ...] per spatial dimension
    pub bounds: Vec<[f32; 2]>,
    /// length = dim
    pub vel_mean: Vec<f32>,
    pub vel_std: Vec<f32>,
    pub acc_mean: Vec<f32>,
    pub acc_std: Vec<f32>,
    /// shape [num_particle_types][particle_type_embedding_dim]
    pub type_embedding: Vec<Vec<f32>>,
    pub num_particle_types: usize,
    pub particle_type_embedding_dim: usize,
}

impl PhysicsConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(bytes)
    }

    /// node_feat_dim = (seq_len - 1) * dim + 2 * dim + particle_type_embedding_dim
    pub fn node_feat_dim(&self) -> usize {
        (self.seq_len - 1) * self.dim + 2 * self.dim + self.particle_type_embedding_dim
    }

    /// edge_feat_dim = dim + 1  (displacement per dim + scalar distance)
    pub fn edge_feat_dim(&self) -> usize {
        self.dim + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_json(dim: usize, seq_len: usize, embed_dim: usize) -> String {
        let bounds: Vec<[f32; 2]> = vec![[0.0, 1.0]; dim];
        let zeros: Vec<f32> = vec![0.0; dim];
        let ones: Vec<f32> = vec![1.0; dim];
        let embed_row: Vec<f32> = vec![0.1; embed_dim];
        let embedding: Vec<Vec<f32>> = vec![embed_row; 9];
        serde_json::json!({
            "dim": dim,
            "seq_len": seq_len,
            "connectivity_radius": 0.15,
            "dt": 0.0025,
            "bounds": bounds,
            "vel_mean": zeros,
            "vel_std": ones,
            "acc_mean": zeros,
            "acc_std": ones,
            "type_embedding": embedding,
            "num_particle_types": 9,
            "particle_type_embedding_dim": embed_dim
        })
        .to_string()
    }

    #[test]
    fn test_from_json_round_trip() {
        let json = sample_json(3, 6, 16);
        let cfg = PhysicsConfig::from_json(json.as_bytes()).unwrap();
        assert_eq!(cfg.dim, 3);
        assert_eq!(cfg.seq_len, 6);
        assert_eq!(cfg.particle_type_embedding_dim, 16);
        assert_eq!(cfg.type_embedding.len(), 9);
        assert_eq!(cfg.type_embedding[0].len(), 16);
    }

    #[test]
    fn test_node_feat_dim_3d() {
        // (6-1)*3 + 2*3 + 16 = 15 + 6 + 16 = 37
        let json = sample_json(3, 6, 16);
        let cfg = PhysicsConfig::from_json(json.as_bytes()).unwrap();
        assert_eq!(cfg.node_feat_dim(), 37);
    }

    #[test]
    fn test_edge_feat_dim() {
        let json = sample_json(3, 6, 16);
        let cfg = PhysicsConfig::from_json(json.as_bytes()).unwrap();
        assert_eq!(cfg.edge_feat_dim(), 4); // 3 + 1
    }
}
