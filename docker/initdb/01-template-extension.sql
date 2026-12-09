-- Install pg_hint_plan in template1 so all newly created databases inherit it.
\c template1
CREATE EXTENSION IF NOT EXISTS pg_hint_plan;
