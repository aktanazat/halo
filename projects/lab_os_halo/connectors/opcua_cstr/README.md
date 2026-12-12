# CSTR over OPC UA

All instruments, data and replays are simulated. No real hardware was used.

`open_session("cstr")` runs an asyncua 1.1.8 server and client on private asyncio threads. The endpoint binds an ephemeral port on `127.0.0.1`, allows only anonymous sessions with `NoSecurity`, and is not registered with discovery services. The connector is for local replay, not external devices.

| Address under `Objects/CSTR` | Wire contract |
| --- | --- |
| `StartSession` | `String SeedHex` (hexadecimal integer), `String Difficulty`, `String FaultsJson` to `String BriefingJson`. Empty fault text selects the simulator's seeded faults; `[]` disables them. |
| `SetFeed`, `SetCooling`, `ReadReactorState`, `SampleOutlet`, `QuenchCool`, `EmergencyStop` | Typed arguments in simulator schema order. Numeric input type `Number` carries `Double` or `Int64`, preserving the value and its representation in the simulator. `QuenchCool` also takes a mode `String`. |
| Method outputs | `Boolean Ok`, `UInt32 Step`, `Boolean Done`, `Double ReactorTemperature_K`, `Double OutletConcentration_mol_L`, `Double BudgetRemaining`, `String ResultJson`. Method success and simulator acceptance are separate. |
| Live Variables | Reactor temperature and rate, outlet concentration, feed and cooling settings, jacket heat removal, elapsed time, alarm and warning fields, step, remaining budget, episode status, and pending readback. Missing warning fields return `BadNoData`. |
| `SnapshotJson` | Read-only `String` containing the canonical simulator snapshot after reset or a tool call. |

The address-space namespace URI is `urn:labos:halo:cstr`. Tool arguments do not contain nullable fields in this simulator. The replay uses three outlet samples across two changes of settings and then parks the reactor. It does not submit a kinetic fit.

Run `python -m connectors.opcua_cstr.demo` for the wire trace. `test_opcua_cstr.py` compares recorded, faulted, refused, and fuzzed calls with the direct simulator, including byte-exact results and snapshots.
