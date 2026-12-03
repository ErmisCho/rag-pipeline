"""Lake paths for local execution and an attached Fabric Lakehouse."""
import os


def table(layer, name, root=None):
    if os.environ.get("LAYOUT", "").lower() == "fabric":
        return f"Tables/{layer}_{name.lstrip('_')}"
    return f"{root or '/app/data/lake/' + layer}/{name}"


def model(name, root=None):
    if os.environ.get("LAYOUT", "").lower() == "fabric":
        return f"Files/_models/{name}"
    return f"{root or '/app/data/lake/gold'}/_models/{name}"
