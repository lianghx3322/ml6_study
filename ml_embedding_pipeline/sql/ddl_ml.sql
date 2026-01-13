CREATE SCHEMA IF NOT EXISTS ml;

CREATE TABLE IF NOT EXISTS ml.feature_versions (
  feature_version TEXT PRIMARY KEY,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  is_active       BOOLEAN NOT NULL DEFAULT FALSE,
  comment         TEXT
);

CREATE TABLE IF NOT EXISTS ml.feature_jobs (
  job_name      TEXT PRIMARY KEY,
  last_match_dt TIMESTAMPTZ,
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ml.match_embeddings_raw (
  match_id         BIGINT NOT NULL,
  feature_version  TEXT NOT NULL,
  cutoff_time      TIMESTAMPTZ NOT NULL,
  generated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  dim              INT NOT NULL,
  emb_raw          REAL[] NOT NULL,
  emb_asia         REAL[],
  emb_bigsmall     REAL[],
  emb_europe       REAL[],
  PRIMARY KEY(match_id, feature_version)
);

CREATE TABLE IF NOT EXISTS ml.match_embeddings_selected (
  match_id         BIGINT NOT NULL,
  feature_version  TEXT NOT NULL,
  cutoff_time      TIMESTAMPTZ NOT NULL,
  generated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  dim              INT NOT NULL,
  emb_selected     REAL[] NOT NULL,
  PRIMARY KEY(match_id, feature_version)
);

CREATE TABLE IF NOT EXISTS ml.team_embeddings (
  team_id          BIGINT NOT NULL,
  feature_version  TEXT NOT NULL,
  generated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  dim              INT NOT NULL,
  emb              REAL[] NOT NULL,
  strength_scalar  REAL,
  PRIMARY KEY(team_id, feature_version)
);

CREATE TABLE IF NOT EXISTS ml.match_team_strength (
  match_id         BIGINT NOT NULL,
  feature_version  TEXT NOT NULL,
  generated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  home_team_id     BIGINT NOT NULL,
  away_team_id     BIGINT NOT NULL,
  home_strength    REAL,
  away_strength    REAL,
  strength_diff    REAL,
  PRIMARY KEY(match_id, feature_version)
);

CREATE INDEX IF NOT EXISTS idx_asia_mid_pid_time
  ON public.asia_odds(match_id, provider_id, change_time);

CREATE INDEX IF NOT EXISTS idx_bigsmall_mid_pid_time
  ON public.bigsmall_odds(match_id, provider_id, change_time);

CREATE INDEX IF NOT EXISTS idx_europe_mid_pid_time
  ON public.europe_odds(match_id, provider_id, change_time);

-- Speed up filtering/order by training window in ml.v_train_matches (match_datetime is stored as timestamp without time zone).
CREATE INDEX IF NOT EXISTS idx_matches_cutoff_tz_status2
  ON public.matches ((match_datetime AT TIME ZONE 'Asia/Shanghai'))
  WHERE status = 2 AND match_datetime IS NOT NULL AND score IS NOT NULL;

-- Speed up join to enabled leagues.
CREATE INDEX IF NOT EXISTS idx_league_sync_settings_enabled_league_id
  ON public.league_sync_settings (league_id)
  WHERE enabled = TRUE;
