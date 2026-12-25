"""
Test tool filtering patterns with servername/toolname format.

Tests that patterns like "web_scraper/*" work correctly with fnmatch.
"""

import pytest

from agent_system.servers.agent.tool_schema_builder import server_matches_patterns, tool_matches_patterns


class TestToolFilteringPatterns:
    """Test tool name pattern matching."""

    def test_server_wildcard_pattern(self):
        """Test that web_scraper/* matches web_scraper/web_scraper."""
        assert tool_matches_patterns("web_scraper", "web_scraper", ["web_scraper/*"])
        assert tool_matches_patterns("extract_text", "web_scraper", ["web_scraper/*"])
        assert not tool_matches_patterns("search", "duckduckgo_search", ["web_scraper/*"])

    def test_complex_wildcard_pattern(self):
        """Test complex pattern like web_sc*/*scrape*."""
        assert tool_matches_patterns("web_scraper", "web_scraper", ["web_sc*/*scrape*"])
        assert tool_matches_patterns("scrape_content", "web_scraper", ["web_sc*/*scrape*"])
        assert not tool_matches_patterns("extract_text", "web_scraper", ["web_sc*/*scrape*"])

    def test_exact_match_pattern(self):
        """Test exact tool name matching."""
        assert tool_matches_patterns("web_scraper", "web_scraper", ["web_scraper/web_scraper"])
        assert not tool_matches_patterns("extract_text", "web_scraper", ["web_scraper/web_scraper"])

    def test_multiple_patterns(self):
        """Test multiple patterns."""
        patterns = ["web_scraper/*", "duckduckgo_search/*"]
        assert tool_matches_patterns("web_scraper", "web_scraper", patterns)
        assert tool_matches_patterns("search", "duckduckgo_search", patterns)
        assert not tool_matches_patterns("get_forecast", "weather", patterns)

    def test_dotted_external_requires_dot_form(self):
        """Discovery gate STRICT: dotted external tool names ('server.tool')
        pass ONLY via the dot form ('server.*' / exact) -- not via
        'server/*' or the bare server name. Regression test against a
        loosening of the security gate when the matcher changes."""
        # The slash form and the bare name do NOT cover dotted externals
        assert not server_matches_patterns("weather.get_forecast", ["weather/*"])
        assert not server_matches_patterns("weather.get_forecast", ["weather"])
        # The dot form and an exact match cover them
        assert server_matches_patterns("weather.get_forecast", ["weather.*"])
        assert server_matches_patterns("weather.get_forecast", ["weather.get_forecast"])
        # The server itself still passes (pass-through to tool filtering)
        assert server_matches_patterns("weather", ["weather/*"])
        assert server_matches_patterns("weather", ["weather"])
        assert server_matches_patterns("weather", ["weather/get_forecast"])

    def test_question_mark_and_seq_globs(self):
        """'?' and '[seq]' globs match (fnmatch runs for all glob metacharacters,
        not just '*')."""
        assert server_matches_patterns("ssh_control_v2", ["ssh_control_v?/*"])
        assert not server_matches_patterns("ssh_control_v22", ["ssh_control_v?/*"])
        assert server_matches_patterns("worker_3", ["worker_[0-9]/run"])

    @pytest.mark.parametrize("pattern, passes", [("*_read", True), ("*", True), ("weather.*", False), ("*.echo", False)])
    def test_a_glob_without_a_server_lets_every_server_through(self, pattern, passes):
        """It can name a tool of any server; one with a dot names external tools, and expanding every server for it
        would be for nothing."""
        assert server_matches_patterns("files", [pattern]) is passes

    def test_the_name_of_a_tool_lets_its_server_through(self):
        assert server_matches_patterns("terminal", ["terminal_execute"])
        assert not server_matches_patterns("term", ["terminal_execute"])
        assert not server_matches_patterns("terminal.execute", ["terminal_execute"])  # an external tool: with the dot

    def test_server_name_still_matches(self):
        """Test that bare server names can still be matched."""
        assert server_matches_patterns("web_scraper", ["web_scraper"])
        assert not server_matches_patterns("web_scraper2", ["web_scraper"])
