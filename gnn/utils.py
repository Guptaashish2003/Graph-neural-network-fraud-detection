import torch as th
import os

def save_model(g, model, path, id_map, mean, std):
    os.makedirs(path, exist_ok=True)

    th.save({
        "model_state": model.state_dict(),
        "id_map": id_map,
        "mean": mean,
        "std": std
    }, os.path.join(path, "model.pth"))

    print("Model saved at:", path)
