# Schema drift playbook
When a source adds a new nullable column, compare the incoming and registered schemas. Quarantine breaking changes such as renamed primary keys or incompatible types. Update the contract and run the integration tests before re-enabling ingestion. Preserve the original raw batch for safe replay.
