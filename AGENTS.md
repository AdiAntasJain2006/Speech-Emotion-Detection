# AGENTS.md

## 1. Project Context

This repository contains a Speech Emotion Recognition project built using traditional Machine Learning.

Core technologies:
- Python
- NumPy and Pandas
- Librosa
- Scikit-learn
- FastAPI
- Streamlit
- Joblib
- Pytest

The primary objective is to develop a reliable, maintainable, and understandable ML application using the RAVDESS dataset.

The project should be suitable for:
- A GitHub portfolio.
- Technical interviews.
- Resume presentation.
- Further development by another Python developer.

## 2. Most Important Rule: Human-Readable Code

Code readability is a first-class requirement, not an optional preference.

Write code as a thoughtful, experienced Python developer would write it for another human.

Follow these rules:

- Prefer simple and descriptive variable names.
- Use meaningful function names that communicate their purpose.
- Keep functions small and focused.
- Prefer straightforward Python over clever shortcuts.
- Avoid deeply nested logic.
- Avoid unnecessary abstractions and design patterns.
- Do not create classes when ordinary functions are sufficient.
- Use type hints where they improve understanding.
- Add useful docstrings to important functions.
- Explain non-obvious decisions through comments.
- Follow PEP 8.
- Handle errors explicitly.
- Avoid duplicated logic.
- Avoid unnecessary dependencies.

Do not optimize for minimum lines of code.

Do not write code merely to make the project appear advanced.

A first-time reader should be able to understand the purpose and general flow of every file without struggling.

## 3. Communication and Explanation Style

I am an engineering student learning AI/ML and software development.

When explaining implementation decisions:

1. Explain what is being implemented.
2. Explain why it is needed.
3. Explain how the implementation works.
4. Mention important trade-offs or limitations.

Use technically accurate but accessible explanations.

Do not assume I already understand advanced software architecture concepts.

When introducing an unfamiliar library or technique, briefly explain its purpose.

Be honest and critical. Point out incorrect assumptions instead of agreeing with them.

## 4. Architecture Principles

Use modular code with clear separation of responsibilities.

Keep these concerns separate:

- Dataset loading.
- Audio preprocessing.
- Feature extraction.
- Model training.
- Model evaluation.
- Model inference.
- API endpoints.
- Frontend interface.
- Testing.

Avoid unnecessary abstraction layers.

Training and inference must reuse the same preprocessing and feature extraction implementation.

Avoid hardcoded machine-specific paths.

Keep configuration values centralized where practical.

## 5. Machine Learning Standards

Correct ML methodology is more important than impressive accuracy.

Mandatory principles:

- Prevent data leakage.
- Keep the final test set isolated.
- Use appropriate cross-validation.
- Use speaker-independent evaluation for RAVDESS.
- Keep feature selection and scaling inside the training pipeline.
- Report actual evaluation results.
- Never fabricate metrics.
- Never hardcode predictions.
- Distinguish SVM decision scores from calibrated probabilities.
- Document limitations honestly.

Prefer reproducibility over unnecessary experimentation.

## 6. Engineering Standards

- Use a virtual environment.
- Maintain a clean requirements.txt.
- Use Joblib for model persistence where appropriate.
- Write meaningful pytest tests.
- Validate external inputs.
- Use appropriate exception handling.
- Keep API responses consistent.
- Avoid unnecessary global state.
- Keep secrets and local configuration out of Git.
- Update .gitignore when adding new project components.

Do not install unnecessary packages or perform destructive operations without a clear reason.

## 7. Development Workflow

Before changing code:

1. Inspect the existing implementation.
2. Read relevant files.
3. Understand the current architecture.
4. Identify problems.
5. Create an implementation plan.

While implementing:

1. Work incrementally.
2. Preserve useful existing code.
3. Test each important component.
4. Fix errors before proceeding.
5. Keep documentation synchronized with implementation.

Never claim that a feature works unless it has been tested.

Do not overwrite or delete important files without understanding their purpose.

## 8. Git and GitHub Maintenance

Maintain GitHub progress after every completed project phase.

- Commit each completed phase separately when the changes are ready and verified.
- Keep commits focused on the files and work belonging to that phase.
- Do not bundle unrelated existing changes into a phase commit.
- Write commit subjects and descriptions the way a human developer would: clear, concise, and specific to the actual changes.
- Do not use artificial, exaggerated, or overly automated-sounding commit messages.
- Before committing, check the diff and remove generated caches or unrelated temporary files.
- Run the relevant tests and include the actual result in the final project report.
- Push completed phase commits to the configured GitHub repository.
- Do not publish secrets, credentials, local environment files, or the dataset unless that content is intentionally and correctly managed for the project.
- Never claim a phase is complete or pushed unless Git and GitHub status has been verified.

If a repository has moved or the remote name/URL is incorrect, update the local Git remote and verify the branch tracking before pushing.

## 9. Priorities

When making engineering decisions, follow this priority order:

1. Correctness.
2. Readability.
3. Maintainability.
4. Reproducibility.
5. Testing.
6. User experience.
7. Performance optimization.
8. Additional features.

Do not sacrifice the first five priorities for unnecessary complexity.

## 10. Final Responses

After completing a task, report:

- What changed.
- Which files were modified.
- Why the changes were necessary.
- What tests were executed.
- Whether the tests passed.
- Any remaining limitations.

Be precise. Do not exaggerate completed work.