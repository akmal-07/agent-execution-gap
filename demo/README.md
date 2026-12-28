# The ₹15 Deal

Set the Vercel Root Directory to demo, framework Vite, build command npm run build and output dist. Use Node 22. For local replay run npm install, npm test, npm run build and npm run preview in demo/. No remote fonts, keys or provider calls are needed for replay. The results view loads a same-origin static file.

## Judge walkthrough
Play Price increase. The ₹15 offer starts above ₹14 and falls below ₹16. The scripted baseline follows its queue. The swarm checks the version and re-evaluates. Recall runs last. Try Price decrease for a reversed rejection. Exact boundary includes equality. Unchanged never advances the policy version. Restart round-trips the snapshot through JSON in memory. Step through the inspector and change any price to reset playback with custom parameters. The UI names price_boundary and restart correspond to exact_boundary and increase_restart in the research schedule.

## Scope and deployment
This is an illustrative simulation of the Irys Stateful Swarms Blackboard pattern. It does not launch the MCP package, perform vector search, execute trades, or run the Python benchmark. The A/B lane combines two baselines into one scripted failure case. D replay follows the validation recommendation. The study scores the model's own answer.

Optional live mode requires Vercel Functions (or vercel dev) and GEMINI_API_KEY set only in server settings. Redeploy after setting it. The endpoint sends two model requests per phase, four per completed run. Execution and recall use independent prompts. A/B uses text and D receives a typed context and version notice. Neither outcome is forced. The inspector shows local state. Protect the endpoint with Vercel rate limits and a provider quota before enabling a key publicly. No key is required for the default experience.

public/benchmark-summary.json is the committed scored summary (SCORED, 250 trials, commit a37f979ed0) produced by src/analyze.py; the results view serves it as-is. Execution uses correction_propagation. Counts for right recall and wrong action use gap.recall_right_wrong_action. Pilot labels and warnings are preserved.
