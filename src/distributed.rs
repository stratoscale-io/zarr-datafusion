//! datafusion-distributed integration: shared wiring for the `worker` and
//! `head` binaries.
//!
//! Both sides must agree on two things or queries fail at execution time:
//!   * the [`ZarrPhysicalCodec`], so a `ZarrExec` serialized on the head can be
//!     decoded on the worker, and
//!   * the metric UDFs, so an aggregate stage running on a worker can resolve
//!     `rmse`, `mae`, etc.
//!
//! [`configure_distributed_builder`] registers the codec on a
//! `SessionStateBuilder`. The metric UDFs are registered separately, on the
//! built `SessionContext`, via [`crate::udfs::register_metric_udfs`]: they must
//! be *appended* to the context's function registry, not set on the builder
//! with `with_aggregate_functions`/`with_scalar_functions`, which *replace* the
//! list and so drop DataFusion's built-in `avg`/`sum`/`count`.

use std::sync::Arc;

use datafusion::common::DataFusionError;
use datafusion::error::Result;
use datafusion::execution::SessionStateBuilder;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    DesiredTaskCountEvent, DesiredTaskCountEventResponse, DistributedExt, DistributedLeafExec,
    ScaleUpLeafNodeEvent, ScaleUpLeafNodeEventResponse, WorkerResolver,
};
use url::Url;

use crate::physical_plan::codec::ZarrPhysicalCodec;
use crate::physical_plan::partition::distribute_specs_across_tasks;
use crate::physical_plan::zarr_exec::ZarrExec;

/// A fixed list of worker URLs (e.g. parsed from `WORKER_URLS`).
///
/// Each entry is one worker: the planner caps tasks-per-stage at the number of
/// URLs, so never collapse the cluster behind a single load-balancer VIP — list
/// the individual worker addresses.
#[derive(Clone, Debug)]
pub struct StaticWorkerResolver {
    urls: Vec<Url>,
}

impl StaticWorkerResolver {
    pub fn new(urls: Vec<Url>) -> Self {
        Self { urls }
    }

    /// Parse a comma-separated list of worker URLs, e.g.
    /// `http://worker1:8080,http://worker2:8080`.
    pub fn from_csv(s: &str) -> Result<Self, url::ParseError> {
        s.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Url::parse)
            .collect::<Result<Vec<_>, _>>()
            .map(Self::new)
    }

    pub fn urls(&self) -> &[Url] {
        &self.urls
    }
}

impl WorkerResolver for StaticWorkerResolver {
    fn get_urls(&self) -> Result<Vec<Url>, DataFusionError> {
        Ok(self.urls.clone())
    }
}

/// Lets `datafusion-distributed` spread a partitioned [`ZarrExec`] across the
/// worker pool: one task per partition slice, which the planner caps at the
/// worker count. Without it, every leaf gets one task, so all of a scan's
/// partitions run on one worker.
pub fn zarr_desired_task_count(
    ev: DesiredTaskCountEvent,
) -> Option<Result<DesiredTaskCountEventResponse>> {
    let exec = ev.plan.downcast_ref::<ZarrExec>()?;
    // < 2 slices: no gain from a network boundary.
    let n = exec.partitions().len();
    (n >= 2).then(|| Ok(DesiredTaskCountEventResponse::soft(n)))
}

/// Hands each of a [`ZarrExec`]'s tasks a disjoint subset of its slices.
pub fn zarr_scale_up_leaf_node(
    ev: ScaleUpLeafNodeEvent,
) -> Option<Result<ScaleUpLeafNodeEventResponse>> {
    let exec = ev.plan.downcast_ref::<ZarrExec>()?;
    let specs = exec.partitions();
    if specs.len() < 2 || ev.task_count <= 1 {
        return None;
    }

    // Caches are dropped (`None`): the codec drops them on the wire anyway and
    // each worker rebuilds the store from `path`.
    let variants = distribute_specs_across_tasks(specs, ev.task_count)
        .into_iter()
        .map(|group| {
            Arc::new(
                ZarrExec::new(
                    exec.schema().clone(),
                    exec.path().to_string(),
                    exec.projection().cloned(),
                    exec.limit(),
                    None,
                    exec.coord_filters().cloned(),
                    None,
                )
                .with_partitions(group)
                .with_store_kind(exec.store_kind().clone()),
            ) as Arc<dyn ExecutionPlan>
        });

    Some(
        DistributedLeafExec::try_new(Arc::clone(ev.plan), variants)
            .map(|leaf| ScaleUpLeafNodeEventResponse::new(Arc::new(leaf))),
    )
}

/// Register the Zarr physical codec and task estimator on a session builder.
///
/// Call this on both the head (coordinator) and every worker so the two sides
/// agree on the wire format and on how scans fan out. Pair it with
/// [`crate::udfs::register_metric_udfs`] on the resulting `SessionContext` so
/// both sides also resolve the same metric functions without clobbering
/// DataFusion's built-in aggregates.
pub fn configure_distributed_builder(builder: SessionStateBuilder) -> SessionStateBuilder {
    builder
        .with_distributed_user_codec(ZarrPhysicalCodec)
        .with_distributed_desired_task_count_handler(zarr_desired_task_count)
        .with_distributed_scale_up_leaf_node_handler(zarr_scale_up_leaf_node)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical_plan::partition::PartitionSpec;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::execution::config::SessionConfig;
    use datafusion::physical_plan::empty::EmptyExec;

    fn desired(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
        let session_config = SessionConfig::new();
        let ev = DesiredTaskCountEvent {
            plan,
            session_config: &session_config,
        };
        zarr_desired_task_count(ev).map(|r| r.unwrap().task_count.get_soft() as usize)
    }

    fn scale_up(
        plan: &Arc<dyn ExecutionPlan>,
        task_count: usize,
    ) -> Option<Arc<dyn ExecutionPlan>> {
        let session_config = SessionConfig::new();
        let ev = ScaleUpLeafNodeEvent {
            plan,
            task_count,
            session_config: &session_config,
        };
        zarr_scale_up_leaf_node(ev).map(|r| r.unwrap().plan)
    }

    /// A `ZarrExec` carrying `n` single-chunk partition slices `[i, i+1)`.
    fn zarr_with_partitions(n: u64) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("lat", DataType::Int64, false),
            Field::new("temperature", DataType::Int64, true),
        ]));
        let specs: Vec<PartitionSpec> = (0..n).map(|i| PartitionSpec::range(i, i + 1)).collect();
        Arc::new(
            ZarrExec::new(
                schema,
                "/tmp/x.zarr".to_string(),
                None,
                None,
                None,
                None,
                None,
            )
            .with_partitions(specs),
        )
    }

    #[test]
    fn estimates_one_task_per_partition() {
        let plan = zarr_with_partitions(7);
        assert_eq!(desired(&plan), Some(7));
    }

    #[test]
    fn no_estimation_for_single_partition() {
        // <2 slices: nothing to distribute, let the default Maximum(1) apply.
        let plan = zarr_with_partitions(1);
        assert!(desired(&plan).is_none());
    }

    #[test]
    fn no_estimation_for_non_zarr_leaf() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema));
        assert!(desired(&plan).is_none());
    }

    #[test]
    fn scale_up_splits_into_uniform_disjoint_variants() {
        let plan = zarr_with_partitions(7);
        let scaled = scale_up(&plan, 3).expect("should produce a DistributedLeafExec");
        let leaf = scaled
            .downcast_ref::<DistributedLeafExec>()
            .expect("scaled node should be a DistributedLeafExec");
        let variants = leaf.variants();

        // One variant per task.
        assert_eq!(variants.len(), 3);

        // All variants must report the SAME partition count (DistributedLeafExec
        // requires it) — here ceil(7/3) = 3.
        let counts: Vec<usize> = variants
            .iter()
            .map(|v| v.properties().partitioning.partition_count())
            .collect();
        assert!(counts.iter().all(|&c| c == 3), "non-uniform: {counts:?}");

        // The non-empty (real) specs across all variants must equal the original
        // 7 slices, in order — disjoint and complete, no dup/drop.
        let real: Vec<PartitionSpec> = variants
            .iter()
            .flat_map(|v| {
                v.downcast_ref::<ZarrExec>()
                    .expect("variant is a ZarrExec")
                    .partitions()
                    .iter()
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .collect();
        let expected: Vec<PartitionSpec> = (0..7).map(|i| PartitionSpec::range(i, i + 1)).collect();
        assert_eq!(real, expected);
    }

    #[test]
    fn scale_up_single_task_is_noop() {
        // task_count == 1: nothing to distribute, leave the plan unchanged.
        let plan = zarr_with_partitions(7);
        assert!(scale_up(&plan, 1).is_none());
    }
}
