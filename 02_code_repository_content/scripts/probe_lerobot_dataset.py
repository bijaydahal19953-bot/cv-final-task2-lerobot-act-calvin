from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    ds = LeRobotDataset(repo_id="xiaoma26/calvin_splitB", root="data/lerobot/xiaoma26/calvin_splitB")
    print("len", len(ds), flush=True)
    print("features", sorted(ds.meta.info.get("features", {}).keys()), flush=True)
    sample = ds[0]
    print("sample keys", sorted(sample.keys()), flush=True)
    for key, value in sample.items():
        if hasattr(value, "shape"):
            print(key, tuple(value.shape), getattr(value, "dtype", None), flush=True)
        else:
            print(key, type(value).__name__, value if isinstance(value, (int, float, str)) else "", flush=True)


if __name__ == "__main__":
    main()
