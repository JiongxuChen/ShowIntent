import sys
import unittest
from unittest.mock import Mock

from showintent_member_d import SpeechAddon, SpeechEvent, buffered_available_at
from showintent_member_d.live_inbox import map_worker_event


def speech(text='给大家看这个杯子'):
    return SpeechEvent(0,1000,1400,text,['cup'],['PRESENTATION_LANGUAGE']).to_dict()


class PortableAddonTests(unittest.TestCase):
    def adapter(self, buffer=6000):
        backend = Mock(head='synthetic-test-backend')
        backend.analyze_event.return_value = {'act':'SHOW','classes':['cup']}
        factory = Mock(return_value=backend)
        addon = SpeechAddon(enabled=True,buffer_ms=buffer,backend_factory=factory)
        return addon,backend,factory

    def test_default_disabled_works_without_team_models_or_dependencies(self):
        before = set(sys.modules)
        addon = SpeechAddon(buffer_ms=6000)
        self.assertFalse(addon.receive(None,received_ms=0,availability='unused'))
        self.assertEqual(addon.deliver(0,wall_now_ms=0),([],[]))
        self.assertFalse(addon.diagnostics()['enabled'])
        self.assertNotIn('faster_whisper',set(sys.modules)-before)
        self.assertNotIn('numpy',set(sys.modules)-before)

    def test_explicit_clock_prevents_accidental_double_buffering(self):
        addon,backend,_ = self.adapter()
        with self.assertRaises(ValueError):
            addon.receive(speech(),received_ms=1500,availability='buffered_source_once')
        backend.analyze_event.assert_not_called()

    def test_future_context_is_not_interpreted_before_utterance_end(self):
        addon,backend,factory = self.adapter()
        addon.receive(speech(),received_ms=1500,availability='raw_completion')
        self.assertEqual(addon.deliver(999,wall_now_ms=6999),([],[]))
        factory.assert_not_called()
        raw,wires = addon.deliver(1000,wall_now_ms=7000)
        self.assertEqual(raw[0].available_at_ms,1000)
        self.assertEqual(wires[0]['available_at_ms'],1000)
        self.assertNotIn('state',wires[0])
        self.assertNotIn('target_id',wires[0])
        backend.validate_event.assert_called_once()

    def test_actual_receipt_is_used_instead_of_earlier_worker_time(self):
        addon,_,_ = self.adapter(0)
        addon.receive(speech(),received_ms=1600,availability='raw_completion')
        self.assertEqual(addon.deliver(1599,wall_now_ms=2000),([],[]))
        self.assertEqual(len(addon.deliver(1600,wall_now_ms=2001)[1]),1)

    def test_old_or_partial_output_cannot_mutate_context(self):
        addon,backend,_ = self.adapter(0)
        partial=speech();partial['is_final']=False
        addon.receive(partial,received_ms=1500,availability='raw_completion')
        self.assertEqual(addon.deliver(1500,wall_now_ms=1500)[1],[])
        addon.receive(speech(),received_ms=1600,availability='raw_completion')
        self.assertEqual(len(addon.deliver(1600,wall_now_ms=1600)[1]),1)
        old=speech('旧结果');old.update(start_ms=0,end_ms=500)
        addon.receive(old,received_ms=1700,availability='raw_completion')
        self.assertEqual(addon.deliver(1700,wall_now_ms=1700)[1],[])
        backend.analyze_event.assert_called_once()

    def test_receiver_snapshot_is_independent_of_caller_mutations(self):
        addon,backend,_ = self.adapter()
        wire=speech();addon.receive(wire,received_ms=1500,availability='raw_completion')
        wire['mentioned_classes'].append('apple');wire['text']='已改写'
        addon.deliver(1000,wall_now_ms=7000)
        seen=backend.analyze_event.call_args.args[0]
        self.assertEqual(seen.mentioned_classes,['cup'])
        self.assertEqual(seen.text,'给大家看这个杯子')

    def test_precomputed_semantics_is_not_trusted(self):
        addon,_,_ = self.adapter()
        wire=speech();wire['semantics']={'act':'untrusted-future'}
        addon.receive(wire,received_ms=1500,availability='raw_completion')
        self.assertEqual(addon.deliver(1000,wall_now_ms=7000)[1][0]['semantics']['act'],'SHOW')

    def test_expiry_is_visible_and_not_forwarded(self):
        addon,backend,_ = self.adapter(0)
        addon.receive(speech(),received_ms=5000,availability='raw_completion')
        self.assertEqual(addon.deliver(5000,wall_now_ms=5000)[1],[])
        backend.analyze_event.assert_not_called()
        self.assertEqual(addon.diagnostics()['reasons'],{'EXPIRED_SPEECH':1})

    def test_late_playback_does_not_backdate_speech(self):
        addon,backend,_ = self.adapter()
        wire=speech();wire.update(end_ms=500,available_at_ms=8000)
        addon.receive(wire,received_ms=8100,availability='raw_completion')
        self.assertEqual(addon.deliver(1000,wall_now_ms=9000),([],[]))
        backend.analyze_event.assert_not_called()
        self.assertEqual(len(addon.deliver(2100,wall_now_ms=9001)[1]),1)

    def test_worker_mapping_moves_content_offset_once(self):
        result=map_worker_event(speech(),ready_relative_ms=1400.1,audio_offset_ms=4,input_guard_ms=26)
        self.assertEqual((result.start_ms,result.end_ms,result.available_at_ms),(4,1004,1431))

    def test_invalid_or_unexpected_wire_fields_are_rejected(self):
        addon,_,_=self.adapter()
        for changes in ({'target_id':'x'},{'available_at_ms':999},{'is_final':1}):
            wire=speech();wire.update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                addon.receive(wire,received_ms=1500,availability='raw_completion')

    def test_disabled_default_and_configuration_are_strict(self):
        for options in ({'enabled':1},{'buffer_ms':True},{'ttl_ms':-1}):
            with self.subTest(options=options),self.assertRaises(ValueError):
                SpeechAddon(**options)
        self.assertEqual(buffered_available_at(1000,1500,6000),1000)


if __name__=='__main__':
    unittest.main()
