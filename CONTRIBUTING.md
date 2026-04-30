# Contributing to LLM Fine-Tuning Guide

Thank you for your interest in contributing! This guide aims to be the most comprehensive and practical resource for LLM fine-tuning and hallucination mitigation.

## Ways to Contribute

- **Content improvements**: Corrections, clarifications, expanded explanations
- **Code examples**: New or improved implementation examples
- **New sections**: Topics not yet covered
- **Bug fixes**: Typos, broken links, formatting issues
- **Case studies**: Real-world fine-tuning experiences

## Contribution Process

### 1. Fork and Clone

```bash
git clone https://github.com/your-username/LLM_Finetuning_Guide.git
cd LLM_Finetuning_Guide
```

### 2. Create a Branch

```bash
git checkout -b feature/your-topic-name
# or
git checkout -b fix/description-of-fix
```

### 3. Make Changes

- Follow the existing style and formatting conventions
- All code examples must be tested and runnable
- Include version numbers for all library dependencies in code blocks
- Verify technical accuracy before submitting

### 4. Test Code Examples

All Python code examples should be verified with:

```bash
# Install dependencies
pip install -r requirements.txt

# Run any standalone scripts
python examples/your_script.py
```

### 5. Submit a Pull Request

- Write a clear PR title and description
- Reference any related issues
- Ensure all checks pass

## Style Guidelines

### Markdown

- Use ATX-style headings (`##` not underline style)
- Code blocks must include language identifier (` ```python `)
- Diagrams described in ASCII or Mermaid format
- Tables used for comparisons, not bullet lists

### Code Examples

- Use type hints in all Python functions
- Include comments for non-obvious logic
- Show both the import and usage
- Always include expected output as comments

```python
from transformers import AutoTokenizer  # >= 4.35.0

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
tokens = tokenizer("Hello, world!", return_tensors="pt")
# Output: {'input_ids': tensor([[...]])}
```

### Technical Accuracy

- Cite papers when referencing research findings
- Include publication year for all paper references
- Flag deprecated APIs with a **[Deprecated as of vX.Y]** notice
- Use conservative benchmark numbers (avoid cherry-picked results)

## Content Standards

### Required Sections Per Module

1. **Learning Objectives** — bullet list of what the reader will know
2. **Conceptual Foundation** — theory and intuition
3. **Implementation** — working code examples
4. **Pitfalls** — common mistakes and how to avoid them
5. **Best Practices** — production-grade recommendations
6. **Key Takeaways** — summary table or bullet points

### Prohibited Content

- Speculation presented as fact
- Untested code examples
- Vendor-specific lock-in advice without alternatives
- Plagiarized content

## Issue Reporting

Use GitHub Issues with the appropriate template:
- `bug_report` — for incorrect information or broken code
- `feature_request` — for new topics or sections

## Code of Conduct

- Be respectful and constructive in all interactions
- Provide evidence for technical disagreements
- Acknowledge uncertainty rather than guessing

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
