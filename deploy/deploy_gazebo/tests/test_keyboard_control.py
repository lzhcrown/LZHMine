import os
import pty
import termios

import pytest

from deploy.deploy_gazebo.lzhmine_gazebo.keyboard_control import (
    POLICY_KEYS, keyboard_terminal, read_key,
)


@pytest.fixture
def terminal():
    master, slave = pty.openpty()
    try:
        yield master, slave
    finally:
        os.close(slave)
        os.close(master)


def test_keys_are_immediate_case_sensitive_and_in_order(terminal):
    master, slave = terminal
    keys = "0pon134wsjlad "
    assert set(keys) == POLICY_KEYS
    with keyboard_terminal(slave):
        os.write(master, (keys + "rW\r").encode())
        assert "".join(read_key(slave) for _ in keys) == keys
        assert read_key(slave) == "r"
        assert read_key(slave) == "W"
        assert "W" not in POLICY_KEYS
        assert read_key(slave) == "\n"


@pytest.mark.parametrize("sequence", [b"\x1b[1~", b"\x1b[1;2D", b"\x1bOP"])
def test_function_keys_cannot_trigger_numbered_modes(terminal, sequence):
    master, slave = terminal
    with keyboard_terminal(slave):
        os.write(master, sequence + b"w")
        assert read_key(slave) == "\x1b"
        assert read_key(slave) == "w"


def test_keyboard_interrupt_restores_terminal(terminal):
    _, slave = terminal
    original = termios.tcgetattr(slave)
    with pytest.raises(KeyboardInterrupt), keyboard_terminal(slave):
        flags = termios.tcgetattr(slave)[3]
        assert not flags & (termios.ICANON | termios.ECHO)
        assert flags & termios.ISIG
        raise KeyboardInterrupt
    assert termios.tcgetattr(slave) == original
