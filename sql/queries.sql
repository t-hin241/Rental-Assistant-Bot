-- Analysis queries on the chatbot DB (Stage 2, step 5; used in Stage 12).
-- They read only chat_logs / chat_sessions: business numbers (top offerings,
-- revenue) live in the website admin dashboard (D37), not here.
-- The time window is the `params` CTE of each query; change it there.
-- Run all:  psql "$DATABASE_URL" -f sql/queries.sql

-- Q1. Turns per business day (Asia/Ho_Chi_Minh) with a 7-day moving average.
WITH params AS (SELECT now() - interval '30 days' AS since),
daily AS (
    SELECT (created_at AT TIME ZONE 'Asia/Ho_Chi_Minh')::date AS day, count(*) AS turns
    FROM chat_logs, params
    WHERE created_at >= params.since
    GROUP BY 1
)
SELECT day,
       turns,
       round(avg(turns) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 1) AS turns_7d_avg
FROM daily
ORDER BY day;

-- Q2. Intent distribution and share of all turns.
WITH params AS (SELECT now() - interval '7 days' AS since)
SELECT coalesce(intent, '(none)') AS intent,
       count(*) AS turns,
       round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
FROM chat_logs, params
WHERE created_at >= params.since
GROUP BY 1
ORDER BY turns DESC;

-- Q3. Per day: share of turns that needed the LLM, fell back to a template,
--     or had a draft rejected by the number guardrail.
WITH params AS (SELECT now() - interval '30 days' AS since)
SELECT (created_at AT TIME ZONE 'Asia/Ho_Chi_Minh')::date AS day,
       count(*) AS turns,
       round(100.0 * avg(used_llm::int), 2)          AS pct_llm,
       round(100.0 * avg(fallback::int), 2)          AS pct_fallback,
       round(100.0 * avg(guardrail_blocked::int), 2) AS pct_guardrail_blocked
FROM chat_logs, params
WHERE created_at >= params.since
GROUP BY 1
ORDER BY 1;

-- Q4. Latency p50 / p95 / max, split by whether the LLM was called
--     (targets: p95 < 1s without LLM, Stage 9).
WITH params AS (SELECT now() - interval '7 days' AS since)
SELECT used_llm,
       count(*) AS turns,
       percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms) AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
       max(latency_ms) AS max_ms
FROM chat_logs, params
WHERE created_at >= params.since
GROUP BY used_llm;

-- Q5. Top 3 website error codes per ISO week (RANK over each week).
WITH params AS (SELECT now() - interval '8 weeks' AS since),
weekly AS (
    SELECT date_trunc('week', created_at AT TIME ZONE 'Asia/Ho_Chi_Minh')::date AS week,
           website_error_code AS code,
           count(*) AS hits
    FROM chat_logs, params
    WHERE created_at >= params.since AND website_error_code IS NOT NULL
    GROUP BY 1, 2
),
ranked AS (
    SELECT *, rank() OVER (PARTITION BY week ORDER BY hits DESC) AS rnk FROM weekly
)
SELECT week, rnk, code, hits FROM ranked WHERE rnk <= 3 ORDER BY week, rnk;

-- Q6. Relabeling queue for the feedback loop: thumbs-down or low intent
--     confidence, with the previous message of the same session for context.
WITH params AS (SELECT now() - interval '7 days' AS since, 0.6::real AS min_conf),
turns AS (
    SELECT l.*,
           lag(message_redacted) OVER (PARTITION BY session_id ORDER BY turn_index) AS previous_message
    FROM chat_logs l
)
SELECT t.created_at, t.session_id, t.turn_index, t.intent, t.intent_confidence, t.feedback,
       t.previous_message, t.message_redacted
FROM turns t, params
WHERE t.created_at >= params.since
  AND (t.feedback = -1 OR t.intent_confidence < params.min_conf)
ORDER BY t.created_at DESC
LIMIT 200;

-- Q7. Booking funnel: furthest booking step reached per session, then how many
--     sessions reached each step and how many got a booking_prefill card.
WITH params AS (SELECT now() - interval '30 days' AS since),
steps(step, ord) AS (
    VALUES ('COLLECT_ITEM', 1), ('COLLECT_VARIANT', 2), ('COLLECT_PACKAGE', 3),
           ('COLLECT_DATE_SLOT', 4), ('COLLECT_FULFILLMENT', 5), ('CHECK_AVAILABILITY', 6),
           ('QUOTE', 7), ('CONFIRM', 8), ('HANDOFF', 9)
),
per_session AS (
    SELECT l.session_id, max(s.ord) AS furthest, bool_or(l.booking_prefill) AS got_prefill
    FROM chat_logs l JOIN steps s ON s.step = l.booking_step, params
    WHERE l.created_at >= params.since
    GROUP BY l.session_id
)
SELECT s.step,
       count(p.session_id) AS sessions_reached,
       count(p.session_id) FILTER (WHERE p.got_prefill) AS with_prefill
FROM steps s
LEFT JOIN per_session p ON p.furthest >= s.ord
GROUP BY s.step, s.ord
ORDER BY s.ord;

-- Q8. Sessions that ended right after a template fallback (last turn of the
--     session was a fallback): a sign the LLM path is hurting users.
WITH params AS (SELECT now() - interval '7 days' AS since),
ordered AS (
    SELECT session_id, turn_index, fallback, created_at,
           lead(turn_index) OVER (PARTITION BY session_id ORDER BY turn_index) AS next_turn
    FROM chat_logs, params
    WHERE created_at >= params.since
)
SELECT count(*) FILTER (WHERE next_turn IS NULL AND fallback) AS ended_after_fallback,
       count(*) FILTER (WHERE next_turn IS NULL)              AS sessions,
       round(100.0 * count(*) FILTER (WHERE next_turn IS NULL AND fallback)
             / nullif(count(*) FILTER (WHERE next_turn IS NULL), 0), 2) AS pct
FROM ordered;

-- Q9. Out-of-scope rate per day (intent ngoai_pham_vi).
WITH params AS (SELECT now() - interval '30 days' AS since)
SELECT (created_at AT TIME ZONE 'Asia/Ho_Chi_Minh')::date AS day,
       count(*) FILTER (WHERE intent = 'ngoai_pham_vi') AS out_of_scope,
       count(*) AS turns,
       round(100.0 * count(*) FILTER (WHERE intent = 'ngoai_pham_vi') / count(*), 2) AS pct
FROM chat_logs, params
WHERE created_at >= params.since
GROUP BY 1
ORDER BY 1;

-- Q10. Tool usage: calls per tool and share of all tool calls.
WITH params AS (SELECT now() - interval '7 days' AS since),
calls AS (
    SELECT unnest(tools) AS tool FROM chat_logs, params WHERE created_at >= params.since
)
SELECT tool, count(*) AS calls, round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
FROM calls
GROUP BY tool
ORDER BY calls DESC;

-- Q11. Turns answered with a policy_version other than the newest one seen,
--      to spot stale policy indexes after the store publishes a new policy.
WITH params AS (SELECT now() - interval '7 days' AS since),
versions AS (
    SELECT policy_version, created_at,
           first_value(policy_version) OVER (ORDER BY created_at DESC) AS newest
    FROM chat_logs, params
    WHERE created_at >= params.since AND policy_version IS NOT NULL
)
SELECT policy_version, newest, count(*) AS turns, max(created_at) AS last_seen
FROM versions
WHERE policy_version <> newest
GROUP BY policy_version, newest
ORDER BY last_seen DESC;

-- Q12. Feedback per intent: thumbs up/down and the down ratio.
WITH params AS (SELECT now() - interval '30 days' AS since)
SELECT intent,
       count(*) FILTER (WHERE feedback = 1)  AS thumbs_up,
       count(*) FILTER (WHERE feedback = -1) AS thumbs_down,
       round(100.0 * count(*) FILTER (WHERE feedback = -1)
             / nullif(count(feedback), 0), 2) AS pct_down
FROM chat_logs, params
WHERE created_at >= params.since
GROUP BY intent
HAVING count(feedback) > 0
ORDER BY pct_down DESC NULLS LAST;

-- Q13. Most common intent transitions inside a session (what customers ask next).
WITH params AS (SELECT now() - interval '30 days' AS since),
pairs AS (
    SELECT lag(intent) OVER (PARTITION BY session_id ORDER BY turn_index) AS from_intent,
           intent AS to_intent
    FROM chat_logs, params
    WHERE created_at >= params.since
)
SELECT from_intent, to_intent, count(*) AS n
FROM pairs
WHERE from_intent IS NOT NULL
GROUP BY 1, 2
ORDER BY n DESC
LIMIT 20;

-- Q14. Website rate-limit hits (429) per hour: input for decision T2.
WITH params AS (SELECT now() - interval '2 days' AS since)
SELECT date_trunc('hour', created_at) AS hour, count(*) AS rate_limited
FROM chat_logs, params
WHERE created_at >= params.since AND website_error_code = 'request.rate_limited'
GROUP BY 1
ORDER BY 1;
