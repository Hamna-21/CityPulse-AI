PROJECT: CS-370 Smart City Delivery Control Tower (second version of the AEGIS OEL). Repo: AEGIS-OEL, Windows 11, Python 3.14.
GROUP: Hamna Mushtaq 486820, Khansa Farooq 471827, Sara Amin 462417, Faiza Malik 475313. OEL instance id 64409bfc.

RULES
1. Every table, CSV, plot, console output, dashboard screen and report figure shows all four full names and CMS IDs (use config.GROUP_STAMP / stamp()). No stamp means not marked.
2. Nothing hard-coded. All instance values (fleet size, capacity, parcel classes, parcels per day, time slots, charging bays, two risk causes, lambda, three disruption events, stress size, rival type/depth, slip) are read from results/project/instance.json. The instructor may change one parameter in the viva, so everything must rerun from parameters.
3. Seeds derive from the CMS IDs. Report numbers come from code output, never typed by hand.
4. Allowed: numpy, scipy, pandas, matplotlib, Streamlit, pgmpy (only to build the network and do exact inference), any LLM library.
   Forbidden: networkx path functions, simpleai, AIMA code, python-constraint, OR-Tools, ready-made Minimax. Write search, Minimax, Alpha-Beta, backtracking, forward checking, min-conflicts and rejection sampling myself.
5. Reuse OEL code; do not rewrite what works. Keep it simple, no extra features beyond the brief.
6. Short functions, plain-language comments. Every member must explain every line in the viva.
7. No API keys anywhere. Cached LLM responses must be labelled cached.
8. After each phase: run pytest, fix failures, then append to STAGE_NOTES.md: what each new file/function does (5 to 10 simple lines) and likely viva questions.
9. If anything is ambiguous, ask before guessing. Stop at the end of each phase and report.
