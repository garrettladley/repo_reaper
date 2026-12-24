//! SQL for background excerpts only. The caller supplies an ASCII identifier
//! and a quote-free log message from the background vocabulary.

use super::Stream;

pub(super) fn statement(out: &mut String, name: &str, message: &str, rng: &mut Stream) {
    let table = rng.pick(&[
        "invoice_events",
        "audit_log",
        "job_runs",
        "webhook_calls",
        "sync_attempts",
        "notifications",
        "change_feed",
        "api_requests",
        "access_log",
        "delivery_log",
        "mail_queue",
        "order_updates",
        "task_history",
        "page_views",
    ]);
    // Derive both sides of a join and the public column label from the same noun.
    let owner = rng.pick(&[
        "account",
        "team",
        "tenant",
        "project",
        "user",
        "workspace",
        "customer",
        "device",
    ]);
    let at = rng.pick(&[
        "created_at",
        "updated_at",
        "received_at",
        "occurred_at",
        "queued_at",
        "recorded_at",
        "started_at",
        "sent_at",
    ]);
    let field = rng.pick(&[
        "message", "details", "summary", "reason", "note", "label", "subject", "action",
    ]);
    let key = rng.pick(&[
        "source", "region", "channel", "kind", "traceId", "status", "reason", "version",
    ]);
    let order = rng.pick(&["ASC", "DESC"]);
    let schemas = ["", "public.", "app.", "audit."];
    let sections = ["meta", "request", "headers", "context", "event"];

    // All fragments are slices. Append them directly in the background fill loop.
    macro_rules! emit {
        ($($part:expr),+ $(,)?) => {{ $(out.push_str($part);)+ }};
    }
    match rng.index(12) {
        0 => emit! {
            "WITH ", name, " AS (SELECT ", owner, "_id, ", rng.pick(&["min", "max"]),
            "(", at, ") AS seen FROM ", table, " GROUP BY ", owner,
            "_id) SELECT * FROM ", name, " ORDER BY seen ", order, ";"
        },
        1 => emit! {
            "SELECT o.id \"", owner, "Id\", coalesce(e.", field, ", '", message, "') AS ", name,
            " FROM ", owner, "s o ", rng.pick(&["LEFT JOIN", "JOIN", "INNER JOIN"]),
            " ", table, " e ON e.", owner, "_id = o.id;"
        },
        2 => emit! {
            "SELECT id, ", rng.pick(&["rank", "dense_rank", "row_number"]),
            "() OVER (PARTITION BY ", owner, "_id ORDER BY ", at, " ", order, ") AS ", name,
            " FROM ", table, " WHERE ", field, " <> '", message, "';"
        },
        3 => emit! {
            "SELECT DISTINCT ON (", owner, "_id) ", owner, "_id, payload->>'", key, "' AS ", name,
            " FROM ", rng.pick(&schemas), table,
            " ORDER BY ", owner, "_id, ", at, " ", order, ", id;"
        },
        4 => emit! {
            "CREATE FUNCTION ", name, "(bigint) RETURNS text[] LANGUAGE sql STABLE AS $$ ",
            "SELECT array_agg(payload #>> '{", rng.pick(&sections),
            ",", key, "}') FROM ", table, " WHERE ", owner, "_id = $1 $$;"
        },
        5 => emit! {
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ", name, " ON ", rng.pick(&schemas), table,
            " (", owner, "_id, ", at, " ", order, ") INCLUDE (id) WHERE ",
            rng.pick(&["deleted_at IS NULL", "active", "status = 'pending'", "NOT archived"]), ";"
        },
        6 => emit! {
            "SELECT id, payload->>'", key, "' AS ", name, " FROM ", table,
            " WHERE ", owner, "_id = $1 AND ", at, " <= now() ORDER BY ", at, " ", order,
            " LIMIT $2 FOR UPDATE SKIP LOCKED;"
        },
        7 => emit! {
            "INSERT INTO ", table, " (", owner, "_id, ", field, ") VALUES ($1, $2) ",
            "ON CONFLICT (", owner, "_id) DO UPDATE SET ", field, " = EXCLUDED.", field,
            " RETURNING ", at, " AS ", name, ";"
        },
        8 => emit! {
            "INSERT INTO `", table, "` (", owner, "_id, ", field, ") VALUES (?, ?) AS ", name,
            " ON DUPLICATE KEY UPDATE ", field, " = ", name, ".", field, ", ", at, " = NOW();"
        },
        9 => emit! {
            "ALTER TABLE `", table, "` ADD COLUMN `", name, "` VARCHAR(",
            rng.pick(&["32", "64", "128", "255"]), ") GENERATED ALWAYS AS ",
            "(JSON_UNQUOTE(JSON_EXTRACT(payload, '$.", rng.pick(&sections), ".", key, "'))) ",
            rng.pick(&["STORED", "VIRTUAL"]), ";"
        },
        10 => emit! {
            "UPDATE ", table, " SET payload = json_set(payload, '$.", field, "', '", message, "') ",
            "WHERE ", owner, "_id = :", owner, " RETURNING ", at, " ", name, ";"
        },
        _ => emit! {
            "SELECT e.", owner, "_id, j.value AS \"", name, "\" FROM ", table,
            " e, json_each(e.payload, '$.", key, "') j WHERE e.", at, " >= datetime('now', '",
            rng.pick(&["-1 hour", "-1 day", "-7 days", "-30 days"]), "');"
        },
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn varied_sql_replays_without_probe_metadata() {
        const NAME: &str = "serialize_attachment_65535";
        const MESSAGE: &str = "analytics attachment not found 65535";
        let render = |rng: &mut Stream| {
            let mut out = String::with_capacity(192);
            statement(&mut out, NAME, MESSAGE, rng);
            out
        };
        let mut rng = Stream(u64::MAX);
        let mut replay = Stream(u64::MAX);
        let mut rows = HashSet::new();
        for _ in 0..2048 {
            let text = render(&mut rng);
            assert_eq!(text, render(&mut replay));
            assert!(text.contains(NAME) && text.ends_with(';'));
            assert!(!text.contains(['/', '\\', '\n', '\r']));
            assert!(text.len() + 2 <= 192); // Room for CRLF in the caller's spare capacity.
            rows.insert(text);
        }
        assert!(rows.len() > 1600);
        for fragment in [
            "WITH ",
            " JOIN ",
            " OVER ",
            "->>",
            "#>>",
            "CREATE INDEX",
            "SKIP LOCKED",
            "ON CONFLICT",
            "ON DUPLICATE KEY",
            "ALTER TABLE",
            "json_set(",
            "json_each(",
        ] {
            assert!(rows.iter().any(|row| row.contains(fragment)), "{fragment}");
        }
        for marker in ["_impl", "target", "gold", "marker", "fix_span"] {
            assert!(!rows.iter().any(|row| row.contains(marker)), "{marker}");
        }
    }
}
