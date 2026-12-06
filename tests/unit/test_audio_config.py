"""Unit tests for audio configuration."""

from iris import audio
from iris.audio import AudioRecorder


class TestAudioRecorderConfig:
    def test_default_values(self):
        recorder = AudioRecorder()
        assert recorder.sample_rate == 16000
        assert recorder.silence_threshold == 0.02
        assert recorder.silence_duration == 2.5

    def test_custom_values(self):
        recorder = AudioRecorder(
            sample_rate=44100,
            silence_threshold=0.05,
            silence_duration=3.0,
        )
        assert recorder.sample_rate == 44100
        assert recorder.silence_threshold == 0.05
        assert recorder.silence_duration == 3.0



class TestInputDevices:
    DEVICES = [
        {"name": "HDA Intel PCH: ALC892 Analog (hw:0,0)", "max_input_channels": 2},
        {"name": "dmix", "max_input_channels": 0},
        {"name": "pulse", "max_input_channels": 32},
        {"name": "default", "max_input_channels": 32},
    ]

    def test_the_microphones_are_listed(self, monkeypatch):
        monkeypatch.setattr(audio.sys, "platform", "darwin")
        monkeypatch.setattr(audio.sd, "query_devices", lambda: self.DEVICES)
        assert AudioRecorder.list_input_devices() == [
            {"index": 0, "name": "HDA Intel PCH: ALC892 Analog (hw:0,0)"},
            {"index": 2, "name": "pulse"},
            {"index": 3, "name": "default"},
        ]

    def test_linux_offers_only_the_systems_default(self, monkeypatch):
        monkeypatch.setattr(audio.sys, "platform", "linux")
        monkeypatch.setattr(audio.sd, "query_devices", lambda: self.DEVICES)
        assert AudioRecorder.list_input_devices() == []
