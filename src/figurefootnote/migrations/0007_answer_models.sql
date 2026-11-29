-- 0.2.0: answer models added from the web UI (/models). The /ask picker offers these next
-- to the ones configured in .env (FF_ANSWER_PROVIDER/FF_ANSWER_MODEL and FF_ANSWER_MODELS);
-- nothing else can be picked. Adding or removing one needs FF_UI_ALLOW_CHANGES. A model is
-- usable only when its provider has an adapter and, if hosted, an API key in .env.

CREATE TABLE answer_models (
    provider   text NOT NULL CHECK (provider ~ '^[a-z][a-z0-9_-]{0,31}$'),
    model      text NOT NULL CHECK (model ~ '^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$'),
    added_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (provider, model)
);
