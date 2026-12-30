import sys
from pathlib import Path

from aioice import stun

sys.path.insert(0, str(Path(__file__).parents[1] / "server"))
import link

PASSWORD = "a-password-of-24-letters"


class Wire:
    def __init__(self):
        self.sent = []

    def sendto(self, data, address):
        self.sent.append((data, address))


def ask(monkeypatch, user, password):
    monkeypatch.setattr(link, "Phone", lambda l, a: type("P", (), {"address": a, "heard": 0})())
    l = link.Link(None, PASSWORD, None, None)
    l.connection_made(Wire())
    m = stun.Message(stun.Method.BINDING, stun.Class.REQUEST, attributes={"USERNAME": user, "USE-CANDIDATE": None})
    m.add_message_integrity(password.encode())
    l.datagram_received(bytes(m), ("192.168.1.9", 5555))
    return l, m


def test_answers_a_phone_with_the_code(monkeypatch):
    l, m = ask(monkeypatch, "oracle:abcd", PASSWORD)
    (data, address), = l.transport.sent
    answer = stun.parse_message(data)
    assert address == ("192.168.1.9", 5555) and answer.transaction_id == m.transaction_id
    assert answer.check_message_integrity(PASSWORD.encode())
    assert answer.attributes["XOR-MAPPED-ADDRESS"] == address
    assert list(l.phones) == ["abcd"]


def test_ignores_everyone_else(monkeypatch):
    for user, password in (("oracle:abcd", "a-wrong-password-24-long"), ("other:abcd", PASSWORD)):
        l, _ = ask(monkeypatch, user, password)
        assert not l.transport.sent and not l.phones
    for junk in (b"", b"\x00", b"\x01" * 40, b"\x16" * 40):
        l.datagram_received(junk, ("192.168.1.9", 5555))
    assert not l.transport.sent and not l.phones


def test_identity_is_kept(tmp_path):
    first, again = link.identity(tmp_path / "i"), link.identity(tmp_path / "i")
    assert link.fingerprint(first[0]) == link.fingerprint(again[0]) and first[1] == again[1]
    assert (tmp_path / "i").stat().st_mode & 0o777 == 0o600
