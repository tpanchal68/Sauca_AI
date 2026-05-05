# Architecture Design

## Design Principles
1. **Stateless Execution**: To ensure scalability within Kubernetes, the platform avoids local session persistence where possible, utilizing centralized caching and database-driven job tracking.
2. **Src-Centric Layout**: All core logic is contained within the `src/` folder to maintain clear separation from configuration and environment files.
3. **1:10:100 Rule**: The architecture prioritizes early defect detection in the `data_pipe_bp` to minimize long-term manufacturing quality costs.

## Blueprint Communication
- **Data Ingest**: Data is uploaded/queried and cached using `cache_crud`.
- **Reconstruction**: The `PipeEngine` can reconstruct dataframes from raw sources by replaying transformation rules stored in `TransformationHistory`.
- **Agentic Layer**: The `api_agent` acts as a high-level orchestrator, mapping natural language to internal API stubs.
