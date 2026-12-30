"""The direct link from the phone: a WebRTC data channel on one UDP port, with nothing to install.

The QR code tells the phone our address, a password and the fingerprint of our key, which is what a
WebRTC offer holds. The phone's answer has no way back to us, and we don't need it:

- As an "ICE-lite" agent we only answer the phone's connection checks. Those are signed with our
  own password, so they also show that the phone has seen the QR code.
- The phone checks our key against the fingerprint. We can't check the phone's, so its first message
  has to be the password again, now over the encrypted channel.
"""

import asyncio
import json
import logging
import secrets
import time

from aioice import stun
from aiortc import RTCCertificate, RTCDtlsTransport, RTCSctpTransport
from aiortc.rtcdtlstransport import RTCDtlsFingerprint, RTCDtlsParameters
from aiortc.rtcsctptransport import RTCSctpCapabilities
from cryptography import x509
from cryptography.hazmat.primitives import serialization

log = logging.getLogger("oracle.link")
USER = "oracle"
SILENCE = 15  # seconds without a connection check before a phone counts as gone; it sends one every few
BIGGEST = 30 * 2**20


def identity(path):
    """Our key and password, kept so that a phone can come back after a restart without a new scan."""
    if path.exists():
        saved = json.loads(path.read_text())
        certificate = RTCCertificate(serialization.load_pem_private_key(saved["key"].encode(), None),
                                     x509.load_pem_x509_certificate(saved["certificate"].encode()))
        if certificate.expires.timestamp() > time.time() + 2 * 86400:
            return certificate, saved["password"]
    certificate, password = RTCCertificate.generateCertificate(), secrets.token_urlsafe(18)
    path.touch(0o600)
    path.write_text(json.dumps({
        "key": certificate._key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode(),
        "certificate": certificate._cert.public_bytes(serialization.Encoding.PEM).decode(), "password": password}))
    return certificate, password


def fingerprint(certificate):
    return next(f.value for f in certificate.getFingerprints() if f.algorithm == "sha-256").replace(":", "").lower()


class Dtls(RTCDtlsTransport):
    def _validate_peer_identity(self, remoteParameters):
        """The phone's fingerprint isn't known. It proves itself with the password instead."""


class Phone:
    """One phone. To the DTLS transport this looks like an ICE transport."""

    role = "controlled"

    def __init__(self, link, address):
        self.link, self.address = link, address
        self.heard = time.monotonic()
        self.packets = asyncio.Queue(20000)
        self.trusted = False
        self.state = None  # what the phone last said about its camera
        self.channel = self.header = None
        self.parts = bytearray()
        self.jobs = set()
        self.task = asyncio.ensure_future(self.run())

    async def _recv(self):
        data = await self.packets.get()
        if data is None:
            raise ConnectionError
        return data

    async def _send(self, data):
        self.link.transport.sendto(data, self.address)

    async def run(self):
        dtls = Dtls(self, [self.link.certificate])
        dtls._set_role("server")
        sctp = RTCSctpTransport(dtls)
        sctp.on("datachannel", self.opened)
        try:
            await asyncio.wait_for(dtls.start(RTCDtlsParameters([RTCDtlsFingerprint("sha-256", "unknown")])), 20)
            if dtls.state != "connected":
                raise ConnectionError("no encrypted connection")
            await sctp.start(RTCSctpCapabilities(65536), 5000)
            while time.monotonic() - self.heard < SILENCE and dtls.state == "connected":
                await asyncio.sleep(1)
        except (ConnectionError, asyncio.TimeoutError) as e:
            log.warning("phone %s: %r", self.address[0], e)
        finally:
            self.link.forget(self)
            await sctp.stop()
            await dtls.stop()

    def opened(self, channel):
        self.channel = channel
        channel.on("message", self.message)

    def say(self, kind, **data):
        if self.channel and self.channel.readyState == "open":
            self.channel.send(json.dumps({"type": kind, **data}))

    def message(self, data):
        try:
            self.take(data)
        except (ValueError, KeyError, TypeError) as e:
            log.warning("phone %s sent something odd: %r", self.address[0], e)
            self.close()

    def take(self, data):
        if isinstance(data, bytes):
            if not self.trusted or self.header is None:
                raise ValueError("unexpected data")
            self.parts += data
            if len(self.parts) > self.header["size"]:
                raise ValueError("more data than announced")
            if len(self.parts) == self.header["size"]:
                header, jpeg = self.header, bytes(self.parts)
                self.header, self.parts = None, bytearray()
                self.start(self.link.on_frame(self, {**header, "received": time.time()}, jpeg))
            return
        message = json.loads(data)
        if not self.trusted:
            if message["type"] != "hello" or not secrets.compare_digest(str(message["password"]).encode(), self.link.password.encode()):
                raise ValueError("wrong password")
            self.trusted = True
            self.link.welcome(self)
            self.say("welcome")
        elif message["type"] == "frame":
            if self.header is not None or not 0 < int(message["size"]) <= BIGGEST:
                raise ValueError("bad frame")
            self.header = {**message, "size": int(message["size"])}
        elif message["type"] == "ping":
            self.say("pong", sent=message.get("sent"), time=time.time())  # to work out how the clocks differ
        else:
            self.start(self.link.on_message(self, message))

    def start(self, work):
        job = asyncio.ensure_future(work)
        self.jobs.add(job)
        job.add_done_callback(self.finished)

    def finished(self, job):
        self.jobs.discard(job)
        if not job.cancelled() and job.exception():
            log.error("handling a message failed", exc_info=job.exception())

    def close(self):
        self.trusted = False
        self.heard = -SILENCE
        try:
            self.packets.put_nowait(None)
        except asyncio.QueueFull:
            pass


class Link(asyncio.DatagramProtocol):
    """Set on_frame(phone, header, jpeg) and on_message(phone, message), both coroutines."""

    def __init__(self, certificate, password, on_frame, on_message):
        self.certificate, self.password = certificate, password
        self.on_frame, self.on_message = on_frame, on_message
        self.phones, self.current = {}, None  # by the name each phone's browser made up
        self.addresses = {}
        self.transport = None
        self.warned = -10

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, address):
        if data and data[0] < 4:
            self.check(data, address)
        elif phone := self.phones.get(self.addresses.get(address)):
            try:
                phone.packets.put_nowait(data)
            except asyncio.QueueFull:
                pass  # it's sent again

    def check(self, data, address):
        """Answer a connection check, if it's signed with our password."""
        key = self.password.encode()
        try:
            request = stun.parse_message(data)
            ours, _, theirs = request.attributes.get("USERNAME", "").partition(":")
            if request.message_method != stun.Method.BINDING or request.message_class != stun.Class.REQUEST or ours != USER or not theirs:
                return
            if not request.check_message_integrity(key):
                if time.monotonic() - self.warned > 10:
                    self.warned = time.monotonic()
                    log.warning("%s has the wrong password: an old QR code?", address[0])
                return
        except ValueError:
            return
        answer = stun.Message(stun.Method.BINDING, stun.Class.RESPONSE, request.transaction_id, {"XOR-MAPPED-ADDRESS": address[:2]})
        answer.add_message_integrity(key)
        self.transport.sendto(bytes(answer), address)
        phone = self.phones.get(theirs)
        if phone is None:
            if len(self.phones) >= 8:
                return
            phone = self.phones[theirs] = Phone(self, address)
        self.addresses[address] = theirs
        phone.heard = time.monotonic() if phone.heard >= 0 else phone.heard
        if "USE-CANDIDATE" in request.attributes:
            phone.address = address

    def welcome(self, phone):
        """The newest phone takes over."""
        log.info("phone %s connected", phone.address[0])
        if self.current and self.current is not phone:
            self.current.close()
        self.current = phone

    def forget(self, phone):
        if phone is self.current:
            log.info("phone %s disconnected", phone.address[0])
            self.current = None
        self.phones = {k: v for k, v in self.phones.items() if v is not phone}
        self.addresses = {k: v for k, v in self.addresses.items() if v in self.phones}
