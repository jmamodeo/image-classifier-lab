# Teaching content

The files in this folder are the lesson text and the control explanations
shown by the app:

- `lessons/` holds one TOML file per lesson. Each starts with a short `summary`
  of the main idea and what the reader will try, follows a familiar experience
  through `[[blocks]]`, and ends with one `[investigation]` using the classifier.
  The file number sets the order;
  keep the topic `key` stable for shared links and **Mark explored**.
- `concepts.toml` holds the "?" help tooltip text for each control, written as a
  short micro lesson, and the longer panel text for most controls.

Start with what the reader can see or try. Explain an idea before naming it.
Use `visual` to pair a block with an illustration or a real observation in
[`lesson_ui.py`](../lesson_ui.py). Describe important changes in words or
numbers too. Keep examples distinct from measured results. An investigation
invites a comparison, not a quiz, and never changes the lab's settings.

Numbers the code also uses are written as placeholders such as
`{default_learning_rate}`. The app fills them in from the same constants the training
code reads, so the text stays in step with the code.

Everything in this folder is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
See [LICENSE-CONTENT](../../LICENSE-CONTENT) for the legal code. The rest of
the repository is under the MIT License.
