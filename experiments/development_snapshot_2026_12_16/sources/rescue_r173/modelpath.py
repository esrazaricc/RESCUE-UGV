def runtime():
    import sys
    from pathlib import Path
    p=Path(__file__).resolve().parent/'model'
    sys.path.insert(0,str(p))
    from perception_runtime import PerceptionRuntime
    return PerceptionRuntime(p/'config.json',sources=['ground'])
