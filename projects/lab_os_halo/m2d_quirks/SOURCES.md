# Sources and research log

Spec prose is guidance for generator code, written by an AI agent. Do not copy it into generated manuals or rows. Manual wording quoted from vendor documents is marked as a quote with its source.

## Coverage

| measure | count |
|---|---|
| web searches sent (`browser round`, 3 rounds) | 108 (31 + 51 + 26) |
| direct page reads in rounds | 4 |
| `browser map` batches | 3 batches, 23 addresses |
| background-tab reads (bot check) | 1 (Keysight "Using *OPC?") |
| pages saved whole to `/private/var/tmp/m2d-quirks/pages/` | 682 text files (597 over 500 characters). About half are off-topic search noise (encyclopedia, retail and dictionary pages for words like "Hamilton", "Ocean" or "Brooks"). |
| pages searched with `rg` for quirk terms | all 682 |
| sources read in detail (sections or whole threads, quotes checked) | 47, listed below |
| forum threads and issues read with all replies | 20 |
| pages set aside under the temperature-controller exclusion | 5 |

## Temperature-controller exclusion

No search targeted temperature controllers. The search `Lakeshore -site:lakeshore.com magnet power supply 625 query "OPC"` was meant for a magnet power supply. It and the generic QCoDeS and SCPI searches returned temperature-controller pages, which the round saved automatically. Five such pages were identified by their titles and moved out of the corpus (to a no-access folder) without being read or used. Model names are left out on purpose:

- one driver-library discussion about a temperature controller
- three temperature-controller or temperature-monitor manuals
- one vendor download index that lists temperature controllers alongside magnet supplies

No spec cites them or depends on them.

## Sources read in detail

Vendor manuals and protocol documents:

1. Mettler Toledo MT-SICS Reference Manual, MA balances 30572180A: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf (Q05, Q06, Q07, Q08, Q09, Q10, Q11, Q13, Q16, Q18, Q20)
2. MT-SICS manuals for NewClassic, XPR and standard lab balances; IND560, IND780 and IND246 terminal manuals (searched for SICS error and overload codes; same scheme). For example https://www.mt.com/dam/product_organizations/laboratory_weighing/basic_weighing/Products/MT-SICS/MANUALS/en/MT-SICS_NewClassic_en_30014405.pdf
3. SRS SR830 manual: https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf (Q02, Q06, Q15, Q19)
4. Cryomagnetics 4G Operating Instruction Manual rev 9.3: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf (Q01, Q05, Q08, Q09, Q10, Q11, Q12, Q14, Q15, Q19, Q20)
5. Newport ESP302 Programmer's Manual: https://api.p1.mks.com/medias/sys_master/npresources/h5f/hab/9954516041758/ESP302%20-%20Programmer's%20Manual/ESP302-Programmer-s-Manual.pdf (Q02, Q04, Q12, Q19)
6. Newport ESP301 User's Manual: https://api.p1.mks.com/medias/sys_master/images/images/hbe/h0e/8797091594270/ESP301-User-manual.pdf (Q13)
7. New Era NE-1000 User Manual: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf (Q03, Q05, Q06, Q08, Q11, Q14, Q15, Q18)
8. Braintree BS-500/BS-1000 manual (New Era OEM): https://www.braintreesci.com/content/product_tmp_uploads/pdf/11576-man.pdf (Q03)
9. Hamilton PSD/6 Technical Manual: https://www.duratec.de/images/produkte/psd6/en/HAMILTON-PSD6-manual-en.pdf (Q03, Q06, Q12, Q17)
10. Harvard Apparatus PHD ULTRA User's Manual 5419-002: https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf (Q01, Q02, Q03, Q05, Q06, Q08, Q15, Q16, Q19)
11. Gilson 321/322 Pumps User's Guide LT801384C (GSIOC chapter): https://www.gilsoncn.com/media/pdf/321322Pumps_UG_LT801384C.pdf (Q01, Q05, Q06, Q17)
12. Keithley 2400 Series User's Manual: https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf (Q04, Q07, Q08, Q09, Q10, Q11, Q14)
13. Keithley 2400 manual (ManualsLib copy, RS-232 terminator page and common SCPI errors): https://www.manualslib.com/manual/1381764/Keithley-Sourcemeter-2400.html (Q02)
14. Keithley 2400 Service Manual (specifications): https://download.tek.com/manual/2400-902-01G-Feb2006Service.pdf (Q13)
15. Keithley 6482 Reference Manual: https://www.cedesa.com.mx/pdf/keithley/keithley_6482_user_manual.pdf (Q13)
16. Keysight E3633A User's Guide (ManualsLib copy): https://www.manualslib.com/manual/1210452/Keysight-E3633a.html (Q15, Q19)
17. Keysight N6700 User's Guide: https://ridl.cfd.rit.edu/products/manuals/agilent/power%20supplies/cd1/Model/N6700usr.pdf (Q13)
18. Keysight "Using *OPC?": https://www.keysight.com/us/en/lib/resources/training-materials/using-opc.html (Q12)
19. SCPI-99 standard: https://previous.ivifoundation.org/docs/scpi-99.pdf (Q04, Q09)
20. Ohaus PR Series manual: https://ohaus.ca/product/pdf/PR_series_man.pdf (Q02, Q07)
21. Pfeiffer TPG 361/362 Communication Protocol BG 5510 BEN: https://www.ajvs.com/library/Pfeiffer_Operating_instructions_TPG361_TPG362_SingleGauge_DualGauge_Controller_Communication_Protocol.pdf (Q07, Q08, Q09, Q10, Q17, Q18)
22. Pfeiffer TPG 256 A manual: https://www.elettra.eu/images/Documents/Materials%20Science/manuals/download/TPG256A.pdf (Q17)
23. Zaber ASCII Protocol Manual: https://www.zaber.com/protocol-manual?protocol=ASCII (Q03, Q05, Q06, Q10, Q14, Q16, Q18, Q19, Q20)
24. American Magnetics Model 430 manual: https://www.americanmagnetics.com/support/manuals/mn-4Q06125PS-430.pdf (Q02, Q08, Q12, Q14)
25. EPICS StreamDevice protocol and tips pages: https://paulscherrerinstitute.github.io/StreamDevice/protocol.html , https://paulscherrerinstitute.github.io/StreamDevice/tipsandtricks.html (Q16, Q18)

Driver code:

26. InstrumentKit Thorlabs LCC25 driver (vendored copy): https://github.com/hebecked/PyDAQ/blob/master/bin/rotational_stage/old/Origin/c-68-37-55-118.hsd1.mi.comcast.net/Python/InstrumentKit-dev/instruments/instruments/thorlabs/lcc25.py (Q01)
27. InstrumentKit `thorlabs_utils.py`: https://raw.githubusercontent.com/instrumentkit/InstrumentKit/main/src/instruments/thorlabs/thorlabs_utils.py (Q05)
28. `thorlabs_apt_device` source: https://thorlabs-apt-device.readthedocs.io/en/latest/_modules/thorlabs_apt_device/devices/aptdevice.html (Q18)
29. Darwin Microfluidics NE-1000 Python tutorial: https://blog.darwin-microfluidics.com/how-to-control-your-ne1000-syringe-pump-with-python/ (Q03)

Forum threads and issues, read with all replies:

30. EEVblog, Rigol DSA815 and PyVISA (21 posts): https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/ (Q02, Q04, Q11, Q12, Q14, Q16, Q20)
31. NI, Keysight 34461A "Error caused by remote command": https://forums.ni.com/t5/Instrument-Control-GPIB-Serial/quot-Error-caused-by-remote-command-quot-in-Keysight-34461A/td-p/4294568 (Q04, Q15, Q20)
32. NI, Compliance issue with Keithley 2400: https://forums.ni.com/t5/LabVIEW/Compliance-Issue-with-Keithley-2400/td-p/3672026 (Q07)
33. NI, undefined header error (N5181A): https://forums.ni.com/t5/Instrument-Control-GPIB-Serial/How-to-get-rid-of-undefined-header-error/td-p/1119545 (Q04)
34. NI, Bronkhorst ProPar issue: https://forums.ni.com/t5/LabVIEW/Bronkhorst-ProPar-Issue/td-p/4474760 (Q11)
35. NI, Timeout expired before operation completed (Keithley 2400): https://forums.ni.com/t5/LabVIEW/Timeout-expired-before-operation-completed/td-p/4211522 (Q12)
36. PyVISA #397 (Keithley 2260B terminator): https://github.com/pyvisa/pyvisa/issues/397 (Q02)
37. PyVISA #637 (HP 3562A queued lines): https://github.com/pyvisa/pyvisa/issues/637 (Q16)
38. pyvisa-py #263 (Siglent multi-part reply): https://github.com/pyvisa/pyvisa-py/issues/263 (Q16)
39. pyvisa-py #432 (UNI-T silent write failure): https://github.com/pyvisa/pyvisa-py/issues/432 (Q19)
40. pymeasure #160 (terminators): https://github.com/pymeasure/pymeasure/issues/160 (Q02)
41. pymeasure #1200 (2450 vs 2400, -113): https://github.com/pymeasure/pymeasure/issues/1200 (Q20)
42. pymeasure discussion #466 (2400 FETCh? over RS-232): https://github.com/pymeasure/pymeasure/discussions/466 (Q10)
43. InstrumentKit #55 (Thorlabs CR-only): https://github.com/instrumentkit/InstrumentKit/issues/55 (Q02)
44. InstrumentKit #184 (34401A terminator): https://github.com/instrumentkit/InstrumentKit/issues/184 (Q02, Q20)
45. InstrumentKit #386 (Yokogawa empty second reply): https://github.com/instrumentkit/InstrumentKit/issues/386 (Q16)
46. Industrial Monitor Direct, Keithley 2400 LabVIEW driver error -113: https://industrialmonitordirect.com/blogs/knowledgebase/keithley-2400-labview-driver-resolving-scpi-error-113 (Q04)
47. SCPIRef, synchronizing multiple instruments: https://scpiref.com/guides/multi-instrument-sync (Q13)

Read and then not cited (off-target or redundant): InstrumentKit #307 (Keithley 195A status word), #185 (HP3458A binary reads), PyVISA #174 (loopback echo test), pymeasure #623 (Parker GV6 init bug), and the openings of pyvisa-py #414 and #472 (Rigol USB binary transfers) and PyVISA #823 (an NI-VISA host bug).

Saved and keyword-searched with `rg`, but not opened in detail: the Gamry Reference 600 operator's manual, the `bronkhorst-propar` docs, the Bronkhorst Modbus manual, the Hamilton Microlab 600 RS-232 manual, Keithley 2002, 2700 and 2750 manuals, Tektronix TDS and TBS programmer manuals, the NI-488.2 manual, the asynDriver docs, and the rest of the corpus.

## Not reached, and why

| source | reason |
|---|---|
| Newport SMC100CC/PP User's Manual (newport.com, redirected to mks.com) | the browser's PDF text extraction failed; a direct download returned an HTML page instead of the PDF |
| Inficon TPG36x operating manual | did not load; the Pfeiffer copy of the same protocol was read instead |
| Thorlabs LCC25 manual (thorlabs.com/drawings) | the page returned 67 bytes; LCC25 behaviour is taken from driver code only |
| Bronkhorst RS232 ProPar manual (notice-facile.com, scribd 917027) | Cloudflare challenge did not clear in `map`; scribd served only an ad shell |
| Newport ESP301 copies on manualzz and manualzilla; SR830 copies on studylib, manualmachine and manualzz | bot checks; the primary vendor PDFs were read instead |
| Hamilton Microlab 500 manual (frankshospitalworkshop.com) | HTTP blocked (App Transport Security, http only) |
| Keithley 6514 manual (lira.epac.to), Keithley 2268S (docs.ampnuts.ru), HP 34401A (purdue.edu) | could not open (connection errors) |
| Gamry Reference 600 specifications (nanopolitan.com) | http only, blocked |
| QCoDeS AMI430 driver source (github blob and raw) | the blob page did not render and the raw URL returned an error page |
| Tecan Cavro XLP, Alicat, PI GCS, Oxford IPS120, Sartorius SBI, MKS 946, Edwards TIC manuals | the searches returned no primary manual (only vendor home pages or unrelated results); no quirk relies on them |

## Repository paths read

- `competition/AKTAN.md`: only line 75 (the board row), through `grep`
- `projects/lab_os/manuals/driver_interface.md`: whole file (allowed exception)
- `projects/lab_os_halo/`: a directory listing (names only) to confirm the target folder; no file under it was opened except this new folder

## Full search and read log

```text
# round 1 (browser round)
search: Mettler Toledo SICS manual "ES" "EL" "S S" "S D" weight response dynamic
search: SICS command set balance "I4" "ZI" response codes
search: Keithley 2400 RS-232 echo terminator "CR LF" manual SYST:COMM:SER:TERM
search: Keithley 2400 "*OPC?" overlapped commands timeout pyvisa
search: Agilent E3631A RS-232 "SYSTem:REMote" error -113 undefined header DTR DSR handshake
search: Harvard Apparatus PHD 2000 RS-232 prompt ":" ">" "<" "*" reply format
search: New Era syringe pump NE-1000 RS-232 response packet STX ETX prompt status
search: Newport ESP301 "TB?" error buffer RS-232 terminator
search: Thorlabs APT protocol status message timeout bug
search: SRS SR830 manual "Interface Ready" "Execution Error" serial poll RS232 overflow
search: Alicat mass flow controller serial ASCII response unit id streaming mode
search: Brooks GF100 Smart DDE HART protocol
search: pyvisa read_termination echo instrument returns command
search: pymeasure issue instrument echo serial adapter
search: qcodes issue "termination" instrument extra newline
search: instrumentkit issue terminator echo
search: EPICS StreamDevice "ExtraInput" "replytimeout" lock timeout busy instrument
search: NI forum VISA timeout "\r\n" vs "\n" instrument terminator
search: eevblog SCPI "*OPC?" vs "*WAI" power supply query returns old value
search: Rigol DP832 SCPI query returns stale value delay after set
search: Keysight power supply "apply" command "-221 Settings conflict" readback
search: Gamry Reference 600 serial potentiostat busy
search: Hamilton PSD syringe pump command "Q" busy status byte backtick "`" "@"
search: Tecan Cavro XCalibur pump status byte busy ready "/0`" "/0@"
search: Cryomagnetics 4G magnet power supply manual remote echo command
search: American Magnetics Model 430 remote interface ramp state "RAMPING" "HOLDING" query
search topic: Oxford Instruments IPS120 command echo and the initial character of the R7 reply
search: Ocean Optics USB2000 serial command "ACK" "NAK" binary mode
search: Gilson 155 detector GSIOC buffered command immediate command
search: Agilent 1100 HPLC pump RS-232 ATC command reply
search: Teledyne ISCO syringe pump D-series serial checksum DASNET

# round 2 (browser round)
search: site:github.com pymeasure issues "echo"
search: site:github.com qcodes issues "visa" "stale" OR "buffer" reply
search: site:github.com pyvisa-py issues serial "termination" "partial"
search: site:github.com pyvisa issues "VI_ERROR_TMO" query after write leftover response
search: site:github.com instrumentkit issues "terminator"
search: site:github.com bluesky ophyd issues serial device busy "IOC"
search: Keithley 2000 RS-232 "the instrument echoes" OR "echo" ":SYST:REM"
search: Lakeshore -site:lakeshore.com magnet power supply 625 query "OPC"
search: "*ESR?" "query unterminated" -420 error SCPI driver bug
search: SCPI error "-410" "Query INTERRUPTED" explanation
search: Keysight 34401A RS-232 "DTR/DSR" handshake "Pacing" XON
search: Keysight 34461A "MEASure" result "+9.90000000E+37" overload
search: "9.9E37" overload SCPI driver handle
search: Keithley 2400 "compliance" status bit reply data string flags
search: Tektronix oscilloscope "HEADER ON" query response includes header ":CH1:SCALE"
search: SCPI "VERBOSE" "HEADER" response format long short form
search: Thorlabs MDT694 piezo controller echo command serial
search: Thorlabs PM100 SCPI query returns unit
search: Pfeiffer TPG 261 gauge protocol ENQ ACK NAK
search: Pfeiffer TPG 362 "ACK" "ENQ" two step query
search: MKS 946 vacuum controller "@253" "ACK" "FF" response
search: Edwards TIC serial "?V" response
search: Sartorius balance SBI protocol "ESC P" print response format "+ 12.345 g"
search: Ohaus balance serial "IP" "?" response unstable "?" weight
search: Newport SMC100 controller state "READY" "MOVING" "NOT REFERENCED" "TS" command
search: Newport SMC100 "TE" error command must read
search: Zaber ASCII protocol reply "BUSY" "IDLE" "WR" warning flags
search: Zaber ASCII "RJ" "BADCOMMAND" reply flags
search: Physik Instrumente GCS "ERR?" error must be queried
search: Bronkhorst ProPar ASCII protocol ":" status message
search: Hamilton Microlab 500 commands ACK "06" busy
search: Tecan Cavro XLP 6000 OEM manual answer block status byte "error" "busy" DT protocol
search: Hamilton PSD/4 syringe pump manual "status byte" busy ready "Q" command
search: Agilent E3631A "SYSTem:REMote" RS-232 "must" "send" remote
search: Keysight E36xx "*OPC?" output settle "VOLT" readback "MEAS:VOLT?" ramp time
search: Keithley 2400 "data elements" ":FORM:ELEM" reply contains five values comma
search: Keithley 6485 picoammeter "SYST:ZCH" zero check reading overflow "+9.9E37"
search: GitHub pymeasure keithley2400 issue "compliance"
search: Thorlabs Kinesis "MGMSG_MOT_MOVE_COMPLETED" missed status message
search: Ocean Insight spectrometer "integration time" read returns previous scan stale spectrum
search: Princeton Applied Research potentiostat 263A GPIB "BUSY" "OVERLOAD" status
search: BioLogic SP-200 "busy" channel error code
search: Alicat serial "?" streaming mode garbled responses "@@"
search topic: SR830 OUTX and no reply to the initial RS232 query
search: NI forum "Error -113" "Undefined header" RS-232 power supply echo
search: NI forum serial instrument "echoes" every command read returns command
search: NI forum "VISA read" returns previous value "flush" buffer "stale"
search: StreamDevice "ExtraInput = Ignore" documentation
search: EPICS StreamDevice documentation "readTimeout" "replyTimeout" "lockTimeout" "PollPeriod"
search: asyn "asynOctetSetInputEos" device echoes command
search: python-ivi issue terminator Agilent RS-232

# round 3 (browser round)
read: https://www.zaber.com/protocol-manual?protocol=ASCII
read: https://www.newport.com/mam/celum/celum_assets/resources/SMC100CC___SMC100PP_-_User_s_Manual.pdf
read: https://www.americanmagnetics.com/support/manuals/mn-4Q06125PS-430.pdf
read: https://github.com/microsoft/Qcodes/blob/main/src/qcodes/instrument_drivers/american_magnetics/AMI430.py
search: Pfeiffer TPG 361 TPG 362 operating instructions pdf "ENQ" "ACK" mnemonics
search: Harvard Apparatus PHD ULTRA syringe pump user manual RS-232 commands prompt ":" ">" "<" "T*"
search: Harvard Apparatus Pump 11 Elite manual "nvram" commands response prompt
search: Tecan Cavro XLP 6000 operating manual pdf "status byte" "answer block"
search: Hamilton PSD/4 syringe pump manual pdf "Status Byte" "busy" "ready"
search: Alicat flow controller manual serial "streaming" "unit ID" "@" command pdf
search: Physik Instrumente GCS 2.0 commands manual "ERR?" "error code" pdf
search: Agilent 34401A user's guide pdf RS-232 "DTR/DSR" "SYSTem:REMote"
search: Keithley 2000 multimeter manual ":FORMat:ELEMents" "READing, UNITs" reply "VDC"
search: Oxford Instruments IPS120-10 superconducting magnet power supply manual commands "?" response
search: SMC100 "commands" "10 ms" OR "rate" controller misses command too fast
search: "*RST" "output" "off" power supply driver bug reset side effect overwritten settings
search: "query" returns previous reply "out of sync" serial instrument python offset by one
search topic: pyserial readline returning the command echo before the reply
search: github instrumentkit issue echo "newport" OR "srs" terminator
search: "*OPC?" returns 1 immediately before output settled power supply ramp slew rate
search: Keysight E36312A "VOLTage:SLEW" output settle time readback "MEASure"
search: "SYST:ERR?" queue "-350" "Queue overflow" driver never reads errors
search: "XON/XOFF" instrument RS-232 lost characters buffer overflow forum
search: syringe pump python driver issue "stall" alarm "A?S" OR "?OOR"
search: Mettler SICS python driver issue "SI" "S D" unstable weight
search: Sartorius balance protocol "ESC P" response format "+ 12.3456 g" stability flag manual
search: Gamry potentiostat serial "overload" "IE range" reading reported clipped
search: Ocean Insight OceanFX OR "Ocean HDX" command protocol ACK NAK checksum
search: Bronkhorst propar ASCII ":" message status reply "error" documentation
search: CVC mass flow MKS "GE50" OR "PI" "RS-485" "@253" "ACK" "NAK" reply

# browser map batches
map: raw.githubusercontent.com AMI430.py (QCoDeS), InstrumentKit lcc25.py, InstrumentKit thorlabs_utils.py, pymeasure esp300.py, pymeasure mettler_toledo/__init__.py
map: github.com/pymeasure/pymeasure/issues?q=echo ; github.com/instrumentkit/InstrumentKit/issues?q=terminator ; github.com/pyvisa/pyvisa/issues?q=echo ; github.com/microsoft/Qcodes/issues?q=stale+reply ; thorlabs.com LCC25-Manual.pdf
map: InstrumentKit issues 386, 184, 307, 55, 185 ; pyvisa issues 174, 637 ; pymeasure issue 623
map: keysight.com using-opc.html ; forums.ni.com Timeout-expired-before-operation-completed ; newport SMC100 manual ; notice-facile Bronkhorst RS232 ; scribd 917027 Bronkhorst RS232
tab: keysight.com using-opc.html (opened in a background tab after the bot check, text extracted)
```
