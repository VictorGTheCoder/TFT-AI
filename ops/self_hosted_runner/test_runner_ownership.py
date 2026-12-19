"""Ownership recovery must never widen into daemon or shared host paths."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("repair", Path(__file__).with_name("repair-ownership.py"))
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.config = {"mount": "/ci/private", "paths": {
            "docker": "/ci/private/ai/docker", "containerd": "/ci/private/ai/containerd",
            "work": "/ci/private/ai/work", "tools": "/ci/private/ai/tools"}}
        self.config.update(runner_uid=1000, runner_gid=1000,
                           filesystem_uuid="20972c3e-6091-4479-a276-2361da043942",
                           ownership_image="ubuntu@sha256:" + "b" * 64)

    def test_only_dedicated_work_and_tools_are_selected(self):
        self.assertEqual(repair.selected_roots(self.config),
                         [Path('/ci/private/ai/work'), Path('/ci/private/ai/tools')])

    def test_daemon_root_or_common_ancestor_is_rejected(self):
        for value in ('/ci/private/ai/docker', '/ci/private/ai', '/ci/private'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.config['paths']['work'] = value
                repair.selected_roots(self.config)

    def test_external_path_is_rejected(self):
        self.config['paths']['tools'] = '/home/shared/toolcache'
        with self.assertRaises(ValueError):
            repair.selected_roots(self.config)

    def test_nested_or_replacement_bind_mount_is_rejected(self):
        roots = repair.selected_roots(self.config)
        for value in ('/ci/private/ai/work', '/ci/private/ai/work/shared'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                repair.reject_nested_mounts(roots, ['/', '/ci/private', value])
        repair.reject_nested_mounts(roots, ['/', '/ci/private', '/ci/private/ai/docker/overlay'])

    def test_timeout_and_cancellation_remove_only_created_container(self):
        identifier = 'a' * 64
        for failure in (subprocess.TimeoutExpired(['docker', 'start'], 300), InterruptedError('cancelled')):
            calls = []
            def fake_run(command, **kwargs):
                calls.append(command)
                if command[:2] == ['docker', 'create']:
                    return subprocess.CompletedProcess(command, 0, stdout=identifier+'\n')
                if command[:2] == ['docker', 'start']:
                    raise failure
                return subprocess.CompletedProcess(command, 0)
            with self.subTest(failure=type(failure).__name__), patch.object(repair.subprocess, 'run', side_effect=fake_run):
                with self.assertRaises(type(failure)):
                    repair.run_owned_repair(self.config, repair.selected_roots(self.config))
            self.assertEqual(calls[-1], ['docker', 'rm', '--force', identifier])
            self.assertIn('--from=0', calls[0])

    def test_active_workload_is_refused_without_stopping_it(self):
        mounts = json.dumps([{'Source': '/ci/private/ai/work', 'Destination': '/work'}])
        with patch.object(repair, 'docker_output', side_effect=['active-id', mounts]), \
                patch.object(repair, 'remove_owned_container') as remove:
            with self.assertRaises(ValueError):
                repair.refuse_active_workloads(repair.selected_roots(self.config))
            remove.assert_not_called()
        with patch.object(repair, 'docker_output', side_effect=['unrelated-id', json.dumps([{'Source': '/data/database'}])]):
            repair.refuse_active_workloads(repair.selected_roots(self.config))

    def test_cancelled_create_is_resolved_by_exact_name_and_scope(self):
        roots = repair.selected_roots(self.config)
        created_name = None
        calls = []
        def fake_run(command, **kwargs):
            nonlocal created_name
            calls.append(command)
            if command[:2] == ['docker', 'create']:
                created_name = command[command.index('--name') + 1]
                raise subprocess.TimeoutExpired(command, 30)
            if command[:2] == ['docker', 'inspect']:
                item = {'id': 'd' * 64, 'name': '/' + created_name,
                        'image': self.config['ownership_image'], 'command': repair.expected_command(self.config),
                        'label': self.config['filesystem_uuid'], 'mounts': [
                            {'Type': 'bind', 'RW': True, 'Source': str(path), 'Destination': '/repair/' + name}
                            for name, path in zip(('work', 'tools'), roots)]}
                return subprocess.CompletedProcess(command, 0, stdout=json.dumps(item))
            return subprocess.CompletedProcess(command, 0)
        with patch.object(repair.subprocess, 'run', side_effect=fake_run):
            with self.assertRaises(subprocess.TimeoutExpired):
                repair.run_owned_repair(self.config, roots)
        self.assertEqual(calls[-1], ['docker', 'rm', '--force', 'd' * 64])

    def test_same_label_cannot_authorize_unrelated_container_removal(self):
        unknown = {'id': 'c' * 64, 'name': '/unrelated-work', 'command': ['sleep', '100']}
        with patch.object(repair, 'docker_output', side_effect=['short-id', json.dumps(unknown)]), \
                patch.object(repair, 'remove_owned_container') as remove:
            with self.assertRaises(ValueError):
                repair.cleanup_prior_repairs(self.config, repair.selected_roots(self.config))
            remove.assert_not_called()

    def test_only_known_stale_temp_outputs_are_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            temporary = work / '_temp'
            (temporary / 'native-runtime').mkdir(parents=True)
            (temporary / 'native-runtime/wheel').write_text('old immutable download')
            (temporary / 'ai-wheels').mkdir()
            (temporary / 'ai-native-receipt.json').write_text('{}')
            (temporary / '_runner_file_commands').mkdir()
            sentinel = temporary / '_runner_file_commands/live'
            sentinel.write_text('current job')
            self.assertEqual(repair.cleanup_task_outputs(work),
                             ['native-runtime', 'ai-wheels', 'ai-native-receipt.json'])
            self.assertEqual(sentinel.read_text(), 'current job')


if __name__ == '__main__':
    unittest.main()
