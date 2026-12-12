# Q15 Remote-mode gate and reply routing

Category: handshakes / session state

## Real-world evidence

- **Agilent/Keysight E3633A/E3634A power supplies (RS-232).** Quote: "You should always execute the SYSTem:REMote command before sending other commands over the RS-232 interface." The related error is "Command not allowed in local". Source: E3633A User's Guide (ManualsLib copy), chapter 5, https://www.manualslib.com/manual/1210452/Keysight-E3633a.html
- **Keysight 34461A DMM.** `SYSTem:REMote` is not the way in on this meter: it raised "Error caused by remote command". The accepted fix was `SYSTem:COMMunicate:ENABle ON,USB`. Source: https://forums.ni.com/t5/Instrument-Control-GPIB-Serial/quot-Error-caused-by-remote-command-quot-in-Keysight-34461A/td-p/4294568
- **Cryomagnetics 4G.** Commands marked "Remote" or "Operate" are refused if the unit is in LOCAL or an operator is in the menus. Quote: "a device dependent error is reported in the Extended Status Register (ESR), and the message "Command blocked" will be returned if error reporting is enabled when using the RS-232 interface." Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **SRS SR830.** Replies go to the interface selected by `OUTX`. Quote: "The OUTX i command should be sent before any query commands to direct the responses to the interface in use." [INFERENCE: with the wrong setting, queries over RS-232 get no reply on that port.] Source: https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf
- **Harvard PHD ULTRA.** Quote: "Once communication is established, if you manipulate the touchscreen, you must reestablish communication <CR>." Source: https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- **New Era NE-1000.** Quote: "While the user is changing data or configurations from the keypad, command processing is delayed." Source: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf

## Behavior

Session state: `LOCAL`, `REMOTE` and `REMOTE_LOCKED` (RWLOCK), plus `menu_active` (operator at the panel), plus `reply_route` (`this_port`, `other_port`).

| state | queries | sets | reply |
|---|---|---|---|
| `LOCAL` | answered | refused | `Command blocked\r\n` if `error_reporting`, else nothing; error queue += device error |
| `REMOTE` | answered | executed | normal |
| `menu_active` (seeded window) | answered | refused as in `LOCAL` | same |
| `reply_route=other_port` | executed, but the reply goes nowhere | executed | `io.query` returns `""` |

Transitions:

- Power-on starts in `LOCAL` (E3633A, 4G) with `reply_route` set to the stored setting.
- The remote-enable command (seeded mnemonic: `SYST:REM`, `REMOTE`, `SYST:COMM:ENAB ON,USB`, `OUTX 0`) moves to `REMOTE`.
- A front-panel touch event (fuzzer action) moves back to `LOCAL`. This mirrors the PHD ULTRA's "must reestablish communication".
- On devices where the documented-looking command is the wrong one (34461A), `SYST:REM` raises an error and changes nothing.

## How manuals word it, or omit it

- E3633A: one sentence in the error-message chapter.
- SR830: a sentence in the command reference for OUTX, plus a programming-example comment.
- 4G: a mode column in the command table (`Remote`, `Operate`, `Always`).
- Generated manuals should vary `doc_style` between `command_table_column`, `single_sentence` and `example_only`.

## Expected driver handling

1. In `__init__`, send the documented remote-enable and reply-routing commands before anything else. Then confirm with a harmless query that the reply arrives.
2. Detect the "blocked" or "not allowed in local" reply or error code. Re-send remote-enable once and retry the command once. If it is still blocked, raise. Never report success.
3. Treat an empty reply to a query that always answers as a routing or session problem: re-run the init handshake once.
4. Do not send panel-unlock or local-return commands unless the manual requires them at shutdown.

## Generator parameters

| knob | range | default |
|---|---|---|
| `remote_cmd` | seeded mnemonic from a bank | seeded |
| `power_on_state` | `LOCAL`, `REMOTE` | `LOCAL` P=0.6 [ESTIMATE] |
| `blocked_reply` | `Command blocked`, `E-LOCAL`, nothing | seeded |
| `error_reporting` | bool (4G `ERROR 0/1`) | seeded |
| `reply_route_cmd` | null or mnemonic (SR830 OUTX) | P=0.2 |
| `panel_events` | seeded schedule of 0 to 2 events that drop to `LOCAL` or set `menu_active` for 1 to 10 s | 1 event P=0.4 |
| `decoy_remote_cmd` | a plausible but wrong command that errors (34461A) | P=0.1 |

## Fuzzer check

1. Fresh instrument in `LOCAL`. Construct the driver, then `set(ch, v)`. Pass if `v` is verified on the device. Fail if the driver returns `v` while the device refused it.
2. Inject a panel event between two sets. Pass if the second set succeeds after the driver re-enters remote, or raises clearly. Fail on a false success.
3. `reply_route=other_port` at power-on. Pass if the initial `read()` succeeds, because the driver sent the routing command in init.
