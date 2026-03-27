.PHONY: install run test-text devices doctor clean

# Install dependencies using uv
install:
	uv pip install -e ".[dev]" 2>/dev/null || uv pip install -e .

# Start the voice daemon
run:
	voice-daemon start

# Test with a text prompt (no mic needed)
test-text:
	voice-daemon test --text "What is the capital of France?"

# List audio devices
devices:
	voice-daemon devices

# Run system diagnostics
doctor:
	voice-daemon doctor

# Clean up
clean:
	rm -rf __pycache__ voice_daemon/__pycache__ voice_daemon/providers/__pycache__
	rm -rf *.egg-info dist build
