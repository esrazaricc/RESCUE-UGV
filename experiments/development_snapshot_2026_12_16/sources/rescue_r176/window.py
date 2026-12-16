def complete(ts):
    return len(ts)>=11 and ts[-1]-ts[0]>=2_000_000_000 and all(b>a for a,b in zip(ts,ts[1:]))
