DROP VIEW IF EXISTS ml.v_train_matches;

CREATE VIEW ml.v_train_matches AS
SELECT
  m.id AS match_id,
  m.league_id,
  (m.match_datetime AT TIME ZONE 'Asia/Shanghai') AS match_datetime,
  m.score::text AS score,
  m.home_id AS home_team_id,
  m.away_id AS away_team_id
FROM public.matches m
JOIN public.league_sync_settings s
  ON s.league_id = m.league_id
WHERE s.enabled = TRUE
  AND m.status = 2
  AND m.match_datetime IS NOT NULL
  AND m.score IS NOT NULL;
