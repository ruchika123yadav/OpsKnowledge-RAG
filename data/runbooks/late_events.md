# Late streaming events
For clickstream, keep a two-hour event-time watermark to bound state. Records arriving beyond the watermark go to a late-event queue. Review the affected event dates and replay the partition through an idempotent merge. Monitor lag and invalid timestamp counts separately.
