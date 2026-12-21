"""Select authored trainer settings for the native checkpoint auditors."""


def trainer_config(document):
    if "trainer" in document:
        trainer = document["trainer"]
        if not isinstance(trainer, dict) or document.get("max_steps") != trainer.get("max_steps"):
            raise ValueError("Combined config and trainer update horizons differ")
        return trainer
    if any(name in document for name in ("orchestrator", "inference", "deployment")):
        raise ValueError("Expected one standalone trainer config or a combined RL config")
    if not {"model", "optim", "ckpt", "max_steps"} <= document.keys():
        raise ValueError("Standalone trainer config is missing required audit settings")
    return document
