"""Validation shared by offline procedural experience proposals."""

import re


def general_rule(text):
    if not isinstance(text, str) or not text.strip() or re.search(r'\d', text):
        raise ValueError('Rules must be general procedures without concrete numbers/dates')
