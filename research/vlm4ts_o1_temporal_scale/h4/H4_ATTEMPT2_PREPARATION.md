# H4 second attempt preparation

2026-10-25. The owner explicitly authorized a new CPU pilot after repair commit `eabdcc4`: “直接授權cpu pilot”. Exactly one new attempt is permitted, with the same five cached A3 series, fixed research configuration, four CPU threads, zero encoder forward and outer TERM900s/KILL+10s watchdog.

The only additional executable change is the fixed attempt2 claim filename; original claim and original terminal evidence remain untouched. The source repair and local regression evidence are in [H4_CPU_REPAIR.md](H4_CPU_REPAIR.md). Root reran the bounded suite after the claim amendment: **33 passed,9 subtests passed in0.21s**. No private scoring was performed during preparation. Independent pre-run review and remote-pushed seal verification precede the authorized invocation; the execution result will be a separate commit.

The original claim SHA verified on kuo is `301a30aee487937c4b0f3977291daac0a8eb3b6414e8f2c7f5fceb98f403a8c6`. Both claim/output nonexistence for attempt2 will be explicitly checked before invocation. No claim reset, deletion, or configurable retry is used. Any new failure consumes attempt2 permanently.

Independent read-only pre-run review found no material issue, verified all amended seal hashes, and independently observed33 tests/9 subtests GREEN. Review did not access private data or validate live integration.
