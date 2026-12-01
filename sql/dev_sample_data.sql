-- Synthetic chat_logs rows for trying sql/queries.sql on a LOCAL dev database.
-- Not real conversations: deterministic generated values only.
-- psql "$DATABASE_URL" -f sql/dev_sample_data.sql

SELECT setseed(0.42);

INSERT INTO chat_logs (
    request_id, session_id, user_ref, turn_index, created_at, message_redacted, reply_redacted,
    intent, intent_confidence, slots, tools, website_error_code, used_llm, llm_rounds, fallback,
    guardrail_blocked, booking_step, booking_prefill, latency_ms, llm_latency_ms, policy_version,
    model_version, feedback
)
SELECT 'dev-' || s || '-' || t,
       'dev-session-' || s,
       NULL,
       t,
       now() - (s % 20) * interval '1 day' + t * interval '1 minute',
       'tin nhắn mẫu ' || t,
       'trả lời mẫu ' || t,
       (ARRAY['chao_hoi','tim_mau','hoi_gia_thue','kiem_tra_con_hang','hoi_tien_coc',
              'tao_booking','ngoai_pham_vi'])[1 + (s + t) % 7],
       round((0.4 + random() * 0.6)::numeric, 2)::real,
       '{}'::jsonb,
       CASE WHEN (s + t) % 3 = 0 THEN ARRAY['search_offerings'] ELSE ARRAY['get_quote','check_availability'] END,
       CASE WHEN (s * t) % 17 = 0 THEN 'rentals.too_many_unpaid_holds'
            WHEN (s * t) % 23 = 0 THEN 'request.rate_limited' END,
       (s + t) % 4 = 0,
       CASE WHEN (s + t) % 4 = 0 THEN 1 ELSE 0 END,
       (s + t) % 29 = 0,
       (s + t) % 31 = 0,
       (ARRAY['COLLECT_ITEM','COLLECT_VARIANT','COLLECT_PACKAGE','COLLECT_DATE_SLOT',
              'CHECK_AVAILABILITY','QUOTE','CONFIRM','HANDOFF'])[1 + least(t, 7)],
       t = 7,
       (150 + random() * 900)::int,
       NULL,
       CASE WHEN s % 10 = 0 THEN 'dev-old' ELSE 'dev-new' END,
       'dev',
       CASE WHEN (s + t) % 11 = 0 THEN -1 WHEN (s + t) % 5 = 0 THEN 1 END
FROM generate_series(1, 60) AS s, generate_series(0, 7) AS t
ON CONFLICT (session_id, turn_index) DO NOTHING;
