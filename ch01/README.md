# Chapter 1: A working cluster: The operational reality

Chapter 1 is orientation. It has no code listings. What it does establish
is the definition of a *working cluster* (section 1.4) that every later
chapter validates against. That definition is captured here as a checklist
you can copy into a run log or a ticket when bringing up a new cluster.

| File | Book reference | Purpose |
|------|----------------|---------|
| `working_cluster_checklist.md` | Section 1.4 | The 5 criteria for a working cluster, each mapped to the command that tests it and the chapter that introduces that command |
| `cluster_archetypes.py` | Table 1.1 | The cluster size archetypes as data, with a helper that estimates power draw for a given node count and GPU generation |

Run the archetype helper with no GPU:

```bash
python cluster_archetypes.py --nodes 8 --gpu h100
```

The power figures are planning values, not measurements.
