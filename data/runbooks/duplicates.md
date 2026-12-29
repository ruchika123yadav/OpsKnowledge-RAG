# Duplicate orders
An order duplicate is identified by the order_id and line_id composite key. Inspect duplicate counts in staging, then deduplicate by the most recent event timestamp. If two conflicting records have identical timestamps, quarantine them instead of choosing arbitrarily. Delta MERGE on the composite key prevents replay from inserting duplicate facts.
