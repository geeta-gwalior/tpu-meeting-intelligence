# Contributing

Thank you for your interest! This project is part of #TorchTPUSprint. All kinds of help are welcome: bug reports, docs fixes, new benchmark results and ideas.

## Rules

1. **No real or confidential meeting data.** Use only made-up (synthetic) meetings. Never post real company, customer or personal information.
2. **No secrets.** Never commit API keys, Hugging Face tokens, service account files, passwords or `.env` files. Use `.env.example` for placeholders only.
3. **Report your setup with benchmark results.** Always write down the hardware (for example, Cloud TPU v6e-1 and zone), the model (for example, `google/gemma-3-4b-it`), the library versions, and the settings (for example, `--max-num-seqs`, `--max-model-len`, number of meetings). Without these, a number cannot be compared.
4. **Do not make up results.** Share only numbers you measured. Say clearly if a cost is calculated and not billed.
5. **Delete your TPUs after testing.** A TPU keeps charging while it is idle. Use the delete command at the end of `step1_tpu_setup_and_serve.sh` and check in the Google Cloud console that nothing is left running.

## How to open an issue

1. Go to the [Issues page](https://github.com/geeta-gwalior/tpu-meeting-intelligence/issues) and search to see if the problem is already there.
2. Click **New issue**.
3. Write a short, clear title. Say what you expected and what happened.
4. For bugs, add the steps to repeat it, your setup (hardware, model, versions) and the error message. Remove any secrets from logs first.

## How to send a pull request

1. **Fork** the repository with the Fork button on GitHub.
2. **Clone** your fork:
   ```bash
   git clone https://github.com/<your-username>/tpu-meeting-intelligence.git
   cd tpu-meeting-intelligence
   ```
3. **Create a branch** with a short name:
   ```bash
   git checkout -b fix-readme-typo
   ```
4. **Set up** as described in the README:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   cp .env.example .env
   ```
5. **Make a small change.** One topic per pull request is easiest to review.
6. **Test your change.**
   - Run the Streamlit demo and check it still works: `.venv/bin/streamlit run demo_ui.py`
   - If you changed a script, run it. Scripts that need a TPU should be tested on a TPU, and you must say so in your pull request.
   - If you could not test something, say that too.
   - Check that you did not add secrets or real data: `git diff`
7. **Commit and push:**
   ```bash
   git add <the files you changed>
   git commit -m "Short description of the change"
   git push origin fix-readme-typo
   ```
8. On GitHub, click **Compare & pull request**. Explain what you changed and why. For benchmark results, add the setup details from rule 3.

Do not change existing result files or charts unless you re-ran the benchmark and explain it in your pull request.

## Questions

Open an issue and ask. Simple questions are welcome.
