import hashlib
from importlib.resources import files

from jinja2 import meta

from prompts import environment


def template_variables(template_name: str) -> set[str]:
    """Find the variables a packaged prompt template and its includes require.

    Args:
        template_name: Template path relative to the prompt templates directory.

    Returns:
        Names of undeclared template variables.
    """
    source = files("prompts").joinpath("templates", template_name).read_text(encoding="utf-8")
    syntax_tree = environment.parse(source)
    variables = set(meta.find_undeclared_variables(syntax_tree))
    for included in meta.find_referenced_templates(syntax_tree):
        if included is not None:
            variables |= template_variables(included)
    return variables


def fingerprint_template(template_name: str) -> str:
    """Fingerprint the rendered wording of a prompt template, including its includes.

    Args:
        template_name: Template path relative to the prompt templates directory.

    Returns:
        SHA-256 digest of the template rendered with `<name>` placeholders.
    """
    placeholders = {name: f"<{name}>" for name in template_variables(template_name)}
    rendered = environment.get_template(template_name).render(**placeholders)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()
