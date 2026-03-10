-- parser/pd/sqlite-schema.sql
-- SQLite schema for Parser PD MVP
-- Scope: preflop-only, PokerDom, offline processing, single-room deterministic pipeline

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS players (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  nick TEXT NOT NULL UNIQUE,
  first_seen_at TEXT,
  last_seen_at TEXT,
  total_observations INTEGER NOT NULL DEFAULT 0,
  total_shown_hands INTEGER NOT NULL DEFAULT 0,
  manual_note TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS player_tags (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  player_id INTEGER NOT NULL,
  tag TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(player_id, tag),
  FOREIGN KEY (player_id) REFERENCES players(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tournaments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  external_key TEXT,
  tournament_name TEXT,
  buy_in_amount REAL,
  buy_in_currency TEXT DEFAULT 'RUB',
  buy_in_bucket TEXT,
  format_code TEXT NOT NULL, -- freezeout | pko | rebuy | reentry | addon | turbo
  is_knockout INTEGER NOT NULL DEFAULT 0,
  allows_reentry INTEGER NOT NULL DEFAULT 0,
  allows_addon INTEGER NOT NULL DEFAULT 0,
  room_code TEXT NOT NULL DEFAULT 'PokerDom',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS import_jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_video_path TEXT NOT NULL,
  source_video_hash TEXT,
  room_code TEXT NOT NULL DEFAULT 'PokerDom',
  layout_code TEXT NOT NULL DEFAULT 'default',
  table_count_expected INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL, -- queued | running | done | failed
  started_at TEXT,
  finished_at TEXT,
  error_text TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS tournament_sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tournament_id INTEGER NOT NULL,
  import_job_id INTEGER,
  session_started_at TEXT,
  session_finished_at TEXT,
  source_video_path TEXT,
  table_count_mode TEXT NOT NULL DEFAULT '1', -- 1 | 4 | 9
  notes TEXT,
  FOREIGN KEY (tournament_id) REFERENCES tournaments(id) ON DELETE CASCADE,
  FOREIGN KEY (import_job_id) REFERENCES import_jobs(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS hands (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tournament_session_id INTEGER NOT NULL,
  hand_index_in_session INTEGER,
  hand_started_at TEXT,
  hand_finished_at TEXT,
  players_left INTEGER,
  paid_places INTEGER,
  stage_code TEXT NOT NULL, -- late_reg | post_late_reg | bubble | itm | near_final_table | final_table | top3 | unknown
  stage_color_code TEXT, -- orange | dark | red | green | unknown
  format_code TEXT NOT NULL,
  table_size_max INTEGER NOT NULL, -- 6 or 8 currently
  table_players_active INTEGER,
  board_visible_preflop_only INTEGER NOT NULL DEFAULT 1,
  confidence_overall REAL,
  confidence_low_flag INTEGER NOT NULL DEFAULT 0,
  raw_context_json TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (tournament_session_id) REFERENCES tournament_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS hand_players (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  hand_id INTEGER NOT NULL,
  player_id INTEGER NOT NULL,
  seat_no INTEGER,
  seat_label TEXT,
  position_code TEXT, -- UTG | UTG1 | HJ | CO | BTN | SB | BB etc.
  stack_bb REAL,
  effective_stack_bb REAL,
  still_in_preflop INTEGER,
  shown_cards_text TEXT,
  shown_cards_source TEXT, -- showdown | voluntary_show | inferred
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(hand_id, player_id),
  FOREIGN KEY (hand_id) REFERENCES hands(id) ON DELETE CASCADE,
  FOREIGN KEY (player_id) REFERENCES players(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS preflop_action_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  hand_id INTEGER NOT NULL,
  player_id INTEGER NOT NULL,
  action_order INTEGER NOT NULL,
  street_code TEXT NOT NULL DEFAULT 'PREFLOP',
  action_type TEXT NOT NULL,
  action_subtype TEXT, -- open_shove | reshove | squeeze | sb_complete | bb_check_vs_complete etc.
  sizing_bb REAL,
  facing_action_type TEXT,
  facing_players_count INTEGER,
  pot_bb_before REAL,
  is_first_aggressor INTEGER NOT NULL DEFAULT 0,
  caused_all_in INTEGER NOT NULL DEFAULT 0,
  confidence_score REAL,
  confidence_low_flag INTEGER NOT NULL DEFAULT 0,
  source_frame_start INTEGER,
  source_frame_end INTEGER,
  raw_action_json TEXT,
  FOREIGN KEY (hand_id) REFERENCES hands(id) ON DELETE CASCADE,
  FOREIGN KEY (player_id) REFERENCES players(id) ON DELETE CASCADE,
  UNIQUE(hand_id, action_order)
);

CREATE TABLE IF NOT EXISTS shown_cards (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  hand_id INTEGER NOT NULL,
  player_id INTEGER NOT NULL,
  cards_text TEXT NOT NULL,
  source_type TEXT NOT NULL, -- showdown | voluntary_show
  stage_code TEXT,
  confidence_score REAL,
  confidence_low_flag INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (hand_id) REFERENCES hands(id) ON DELETE CASCADE,
  FOREIGN KEY (player_id) REFERENCES players(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS confidence_flags (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  entity_type TEXT NOT NULL, -- frame | hand | action | shown_cards
  entity_id INTEGER NOT NULL,
  field_name TEXT NOT NULL,
  severity TEXT NOT NULL DEFAULT 'low',
  message TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS player_aggregates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  player_id INTEGER NOT NULL,
  position_code TEXT,
  stage_code TEXT,
  stack_bucket TEXT,
  format_code TEXT,
  buy_in_bucket TEXT,
  table_size_bucket TEXT,
  metric_code TEXT NOT NULL, -- open_raise_pct | three_bet_pct | shove_pct etc.
  sample_size INTEGER NOT NULL DEFAULT 0,
  metric_value REAL,
  computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (player_id) REFERENCES players(id) ON DELETE CASCADE,
  UNIQUE(player_id, position_code, stage_code, stack_bucket, format_code, buy_in_bucket, table_size_bucket, metric_code)
);

CREATE TABLE IF NOT EXISTS field_aggregates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  position_code TEXT,
  stage_code TEXT,
  stack_bucket TEXT,
  format_code TEXT,
  buy_in_bucket TEXT,
  table_size_bucket TEXT,
  metric_code TEXT NOT NULL,
  sample_size INTEGER NOT NULL DEFAULT 0,
  metric_value REAL,
  computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(position_code, stage_code, stack_bucket, format_code, buy_in_bucket, table_size_bucket, metric_code)
);

CREATE INDEX IF NOT EXISTS idx_players_nick ON players(nick);
CREATE INDEX IF NOT EXISTS idx_player_tags_tag ON player_tags(tag);
CREATE INDEX IF NOT EXISTS idx_hands_stage ON hands(stage_code);
CREATE INDEX IF NOT EXISTS idx_hands_session ON hands(tournament_session_id);
CREATE INDEX IF NOT EXISTS idx_hand_players_player ON hand_players(player_id);
CREATE INDEX IF NOT EXISTS idx_preflop_actions_player ON preflop_action_events(player_id);
CREATE INDEX IF NOT EXISTS idx_preflop_actions_hand ON preflop_action_events(hand_id);
CREATE INDEX IF NOT EXISTS idx_shown_cards_player ON shown_cards(player_id);
CREATE INDEX IF NOT EXISTS idx_tournaments_buyin_bucket ON tournaments(buy_in_bucket);
