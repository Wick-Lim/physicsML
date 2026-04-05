use tract_onnx::prelude::*;

pub struct GNSModel {
    model: SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>,
    pub dim: usize,
    pub node_feat_dim: usize,
    pub edge_feat_dim: usize,
}

impl GNSModel {
    /// Load a GNS ONNX model from raw bytes.
    ///
    /// Expected ONNX inputs (in order):
    ///   0: node_features  (N, node_feat_dim) f32
    ///   1: edge_index     (2, E)             i64
    ///   2: edge_features  (E, edge_feat_dim) f32
    /// Expected ONNX output:
    ///   0: accelerations  (N, dim)           f32
    pub fn load(model_bytes: &[u8], dim: usize, node_feat_dim: usize, edge_feat_dim: usize) -> TractResult<Self> {
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(model_bytes))?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self { model, dim, node_feat_dim, edge_feat_dim })
    }

    /// Run inference.
    ///
    /// Args:
    ///   node_features: flat f32, length N * node_feat_dim, row-major
    ///   edge_index:    flat i64, length 2 * E, row-major [senders | receivers]
    ///   edge_features: flat f32, length E * edge_feat_dim, row-major
    ///   n_particles:   N
    ///   n_edges:       E
    ///
    /// Returns: flat f32, length N * dim — normalized accelerations.
    pub fn infer(
        &self,
        node_features: &[f32],
        edge_index: &[i64],
        edge_features: &[f32],
        n_particles: usize,
        n_edges: usize,
    ) -> TractResult<Vec<f32>> {
        let node_feat_tensor = tract_ndarray::Array2::from_shape_vec(
            (n_particles, self.node_feat_dim),
            node_features.to_vec(),
        )?
        .into_tensor();

        let edge_index_tensor = tract_ndarray::Array2::from_shape_vec(
            (2, n_edges),
            edge_index.to_vec(),
        )?
        .into_tensor();

        let edge_feat_tensor = tract_ndarray::Array2::from_shape_vec(
            (n_edges, self.edge_feat_dim),
            edge_features.to_vec(),
        )?
        .into_tensor();

        let outputs = self.model.run(tvec![
            node_feat_tensor.into(),
            edge_index_tensor.into(),
            edge_feat_tensor.into(),
        ])?;

        let acc_array = outputs[0].to_array_view::<f32>()?;
        Ok(acc_array.iter().copied().collect())
    }
}
