"""Work on a machine: run a command, move files up and down, check the connection, list the machines."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .base import _ANSWER_STREAM_CAP, _capped, _flags
from .tools_background import BackgroundTools

logger = logging.getLogger(__name__)


class RemoteTools(BackgroundTools):
    """Work on a machine: run a command, move files up and down, check the connection, list the machines."""

    async def list_machines(self, params: dict[str, Any]) -> dict[str, Any]:
        """List all configured SSH machines.

        Args:
            params: Parameters containing optional tags filter

        Returns:
            Dict with list of machines
        """
        tags = params.get('tags')
        status = params.get('_status')

        # Send status update
        if status:
            await status.progress(
                "Listing: machines" + (f" with tags {tags}" if tags else ""),
                meta={'tags': tags}
            )

        machines = self.connection_manager.list_machines(tags=tags)

        logger.debug(f"Listed {len(machines)} machines" + (f" with tags {tags}" if tags else ""))

        # Send completion status
        if status:
            if len(machines) == 1:
                await status.end(
                    "Listed: 1 machine" + (f" with tags {tags}" if tags else ""),
                    meta={'count': len(machines), 'tags': tags}
                )
            else:
                await status.end(
                    f"Listed: {len(machines)} machines" + (f" with tags {tags}" if tags else ""),
                    meta={'count': len(machines), 'tags': tags}
                )

        return {
            'machines': machines,
            'count': len(machines)
        }

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """Execute command on one or more remote machines.

        Args:
            params: Parameters containing machine, command, timeout, check_exit_code

        Returns:
            Dict with command results for each machine
        """
        refused = await _flags(params, {"background": False, "wake": False, "check_exit_code": True})
        if refused:
            return refused
        if params['background']:
            return await self._execute_background(params)

        machine = params.get('machine')
        command = params.get('command')
        timeout = params.get('timeout')
        check_exit_code = params.get('check_exit_code', True)
        status = params.get('_status')  # Injected by call_with_status

        if not machine:
            raise ValueError("Missing required parameter: machine")
        if not command:
            raise ValueError("Missing required parameter: command")

        # Handle single machine or list of machines
        machines = [machine] if isinstance(machine, str) else machine

        logger.info(f"Executing command on {len(machines)} machine(s): {command}")

        # Send status update with command details
        if status:
            machine_str = machines[0] if len(machines) == 1 else f"{len(machines)} machines"
            # Truncate command if too long for status display
            cmd_display = command if len(command) <= 60 else command[:57] + "..."
            await status.progress(
                f"Executing: {machine_str}: {cmd_display}",
                meta={
                    'machines': machines,
                    'command': command,
                    'timeout': timeout
                }
            )

        # Execute commands in parallel
        tasks = []
        for machine_name in machines:
            task = self.connection_manager.execute_command(
                machine_name,
                command,
                timeout=timeout
            )
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        responses = []
        for machine_name, result in zip(machines, results):
            if isinstance(result, Exception):
                logger.info(f"Command failed on {machine_name}: {result}")
                response = {
                    'machine': machine_name,
                    'command': command,
                    'error': str(result),
                    'success': False
                }
            else:
                # History is logged by connection_manager.execute_command()
                response = {
                    'machine': result.machine,
                    'command': result.command,
                    # Bounded: `cat big.log` returned megabytes into the
                    # model's context. The tail is kept, where errors stand.
                    'stdout': _capped(result.stdout),
                    'stderr': _capped(result.stderr),
                    'exit_code': result.exit_code,
                    'duration': result.duration,
                    # Contract change, deliberate: a caller who passes
                    # check_exit_code=false has declared a non-zero exit
                    # acceptable. Without this the counters below and the
                    # status branch called a tolerated exit a failure --
                    # while the response carried no `error` key, because the
                    # branch below only sets one when check_exit_code is on.
                    # Consumers enumerated 2026-09-02: no CODE reads this
                    # field outside this method (no endpoint, template or
                    # test); it is read by the calling AGENT, in the returned
                    # `results` list and the `successful`/`failed` counts --
                    # which is exactly where the two answers used to disagree.
                    # A command that ended without an exit status did not
                    # finish: no check_exit_code=false makes that a success.
                    'success': result.ended is None and (result.exit_code == 0 or not check_exit_code)
                }

                if result.ended is not None:
                    response['error'] = result.ended
                elif check_exit_code and result.exit_code != 0:
                    response['error'] = f"Command failed with exit code {result.exit_code}"
                if any(len(text or "") > _ANSWER_STREAM_CAP for text in (result.stdout, result.stderr)):
                    response['truncated'] = True

            responses.append(response)

        # Send completion status with summary
        if status:
            successful = sum(1 for r in responses if r.get('success', False))
            failed = sum(1 for r in responses if not r.get('success', False))

            # Same budget as the progress line at :134 -- the END replaces it
            # in the WebUI, so capping it harder loses information twice.
            cmd_display = command if len(command) <= 60 else command[:57] + "..."
            machine_str = machines[0] if len(machines) == 1 else f"{len(machines)} machines"
            # The outcome sits right here and used to be dropped -- one
            # short summary, not a per-machine list: the line has to fit.
            if len(machines) == 1:
                r = responses[0]
                detail = f"exit {r.get('exit_code')} in {r.get('duration', 0):.1f}s"
            else:
                detail = f"{successful} ok"

            # Outcome first: the WebUI cuts the line at the right edge, so a
            # long command in front would take the result with it.
            if failed == 0:
                await status.end(
                    f"{machine_str}: {detail} -- {cmd_display}",
                    meta={
                        'successful': successful,
                        'failed': failed,
                        'command': command
                    }
                )
            else:
                first_error = next(
                    (str(r.get('error') or r.get('stderr', ''))[:60]
                     for r in responses if not r.get('success', False)), '')
                await status.error(
                    f"{machine_str}: {successful} ok, {failed} failed"
                    + (f" ({first_error})" if first_error else "")
                    + f" -- {cmd_display}",
                    meta={
                        'successful': successful,
                        'failed': failed,
                        'command': command
                    }
                )

        answer = {
            'results': responses,
            'total_machines': len(machines),
            'successful': sum(1 for r in responses if r.get('success', False)),
            'failed': sum(1 for r in responses if not r.get('success', False))
        }
        if params.get('wake'):
            # Asking for a wake here used to be answered with nothing at
            # all. There is nothing to wake for: the results are here.
            answer['wake'] = False
            answer['wake_note'] = ("wake applies to background=true only; these "
                                   "ran in the foreground and their results are "
                                   "in this answer")
        return answer

    async def upload_file(self, params: dict[str, Any]) -> dict[str, Any]:
        """Upload file to remote machine(s).

        Args:
            params: Parameters containing machine, local_path, remote_path, mode

        Returns:
            Dict with upload results
        """
        machine = params.get('machine')
        local_path = params.get('local_path')
        remote_path = params.get('remote_path')
        mode = params.get('mode')
        status = params.get('_status')

        if not machine:
            raise ValueError("Missing required parameter: machine")
        if not local_path:
            raise ValueError("Missing required parameter: local_path")
        if not remote_path:
            raise ValueError("Missing required parameter: remote_path")
        local_path = self._local_file(local_path, write=False)

        # Handle single machine or list of machines
        machines = [machine] if isinstance(machine, str) else machine

        logger.info(f"Uploading file to {len(machines)} machine(s): {local_path} -> {remote_path}")

        # Send status update
        if status:
            machine_str = machines[0] if len(machines) == 1 else f"{len(machines)} machines"
            import os
            filename = os.path.basename(local_path)
            await status.progress(
                f"Uploading: {machine_str}: {filename} → {remote_path}",
                meta={
                    'machines': machines,
                    'local_path': local_path,
                    'remote_path': remote_path,
                    'mode': mode
                }
            )

        # Upload to all machines in parallel
        tasks = []
        for machine_name in machines:
            task = self.connection_manager.upload_file(
                machine_name,
                local_path,
                remote_path,
                mode=mode
            )
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        responses = []
        for machine_name, result in zip(machines, results):
            if isinstance(result, Exception):
                logger.info(f"Upload failed on {machine_name}: {result}")
                responses.append({
                    'machine': machine_name,
                    'error': str(result),
                    'success': False
                })
            else:
                response = {
                    'machine': result.machine,
                    'local_path': result.local_path,
                    'remote_path': result.remote_path,
                    'bytes_transferred': result.bytes_transferred,
                    'duration': result.duration,
                    'success': result.success
                }
                if not result.success:
                    # A failed transfer comes back as a result, not an
                    # exception; its reason used to be dropped right here.
                    response['error'] = result.error
                responses.append(response)

        # Send completion status
        if status:
            successful = sum(1 for r in responses if r.get('success', False))
            failed = sum(1 for r in responses if not r.get('success', False))
            total_bytes = sum(r.get('bytes_transferred', 0) for r in responses if r.get('success'))

            # Format bytes nicely
            if total_bytes < 1024:
                size_str = f"{total_bytes} B"
            elif total_bytes < 1024 * 1024:
                size_str = f"{total_bytes / 1024:.1f} KB"
            else:
                size_str = f"{total_bytes / (1024 * 1024):.1f} MB"

            machine_str = machines[0] if len(machines) == 1 else f"{len(machines)} machines"
            # Get filename from local_path
            import os
            filename = os.path.basename(local_path)

            if failed == 0:
                await status.end(
                    f"Uploaded: {machine_str}: {filename} → {remote_path} ({size_str})",
                    meta={'successful': successful, 'bytes': total_bytes}
                )
            else:
                first_error = next((str(r.get('error') or '')[:60] for r in responses
                                    if not r.get('success', False)), '')
                await status.error(
                    f"Upload failed: {machine_str}: {filename} ({successful} ok, {failed} failed"
                    + (f": {first_error})" if first_error else ")"),
                    meta={'successful': successful, 'failed': failed}
                )

        return {
            'results': responses,
            'total_machines': len(machines),
            'successful': sum(1 for r in responses if r.get('success', False)),
            'failed': sum(1 for r in responses if not r.get('success', False))
        }

    async def download_file(self, params: dict[str, Any]) -> dict[str, Any]:
        """Download file from remote machine.

        Args:
            params: Parameters containing machine, remote_path, local_path

        Returns:
            Dict with download result
        """
        machine = params.get('machine')
        remote_path = params.get('remote_path')
        local_path = params.get('local_path')
        status = params.get('_status')

        if not machine:
            raise ValueError("Missing required parameter: machine")
        if not remote_path:
            raise ValueError("Missing required parameter: remote_path")
        if not local_path:
            raise ValueError("Missing required parameter: local_path")
        local_path = self._local_file(local_path, write=True)

        logger.info(f"Downloading file from {machine}: {remote_path} -> {local_path}")

        # Send status update
        if status:
            import os
            filename = os.path.basename(remote_path)
            await status.progress(
                f"Downloading: {machine}: {filename}",
                meta={
                    'machine': machine,
                    'remote_path': remote_path,
                    'local_path': local_path
                }
            )

        try:
            result = await self.connection_manager.download_file(
                machine,
                remote_path,
                local_path
            )
            if not result.success:
                # A failed transfer is a result, not an exception: the reason
                # and the error line are the except branch's
                raise RuntimeError(result.error)

            # Send completion status
            if status:
                if result.bytes_transferred < 1024:
                    size_str = f"{result.bytes_transferred} B"
                elif result.bytes_transferred < 1024 * 1024:
                    size_str = f"{result.bytes_transferred / 1024:.1f} KB"
                else:
                    size_str = f"{result.bytes_transferred / (1024 * 1024):.1f} MB"

                # Get filename from remote_path
                import os
                filename = os.path.basename(remote_path)

                await status.end(
                    f"Downloaded: {machine}: {filename} ({size_str})",
                    meta={'bytes': result.bytes_transferred, 'duration': result.duration}
                )

            return {
                'machine': result.machine,
                'remote_path': result.remote_path,
                'local_path': result.local_path,
                'bytes_transferred': result.bytes_transferred,
                'duration': result.duration,
                'success': result.success
            }
        except Exception as e:
            logger.info(f"Download failed: {e}")

            # Send error status
            if status:
                import os
                filename = os.path.basename(remote_path)
                await status.error(
                    f"Download failed: {machine}: {filename} - {str(e)}",
                    meta={'error': str(e)}
                )

            return {
                'machine': machine,
                'error': str(e),
                'success': False
            }

    async def check_connection(self, params: dict[str, Any]) -> dict[str, Any]:
        """Check SSH connection health for machine(s).

        Args:
            params: Parameters containing optional machine filter

        Returns:
            Dict with connection status for each machine
        """
        machine = params.get('machine')
        status = params.get('_status')

        # Determine which machines to check
        if machine is None:
            # Check all machines
            machines = list(self.connection_manager.machines.keys())
        elif isinstance(machine, str):
            machines = [machine]
        else:
            machines = machine

        logger.info(f"Checking connection health for {len(machines)} machine(s)")

        # Send status update
        if status:
            machine_str = machines[0] if len(machines) == 1 else f"{len(machines)} machines"
            await status.progress(
                f"Checking: {machine_str}",
                meta={'machines': machines}
            )

        # Check connections in parallel
        tasks = []
        for machine_name in machines:
            # Use lazy=False for explicit connection checks via tool
            # (LLM explicitly requested status check, so actually test connection)
            task = self.connection_manager.check_connection(machine_name, lazy=False)
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        statuses = []
        for machine_name, result in zip(machines, results):
            if isinstance(result, Exception):
                statuses.append({
                    'machine': machine_name,
                    'connected': False,
                    'error': str(result)
                })
            else:
                statuses.append(result)

        # Send completion status
        if status:
            connected = sum(1 for s in statuses if s.get('connected', False))
            disconnected = sum(1 for s in statuses if not s.get('connected', False))

            machine_str = machines[0] if len(machines) == 1 else f"{len(machines)} machines"

            if disconnected == 0:
                # Calculate average latency
                avg_latency = sum(s.get('latency_ms', 0) for s in statuses if s.get('connected')) / max(connected, 1)
                await status.end(
                    f"Connected: {machine_str} ({avg_latency:.0f}ms)",
                    meta={'connected': connected, 'avg_latency_ms': avg_latency}
                )
            else:
                # Some machines are down - this is informational, not an error
                await status.end(
                    f"Status: {machine_str}: {connected} up, {disconnected} down",
                    meta={'connected': connected, 'disconnected': disconnected}
                )

        return {
            'statuses': statuses,
            'total_machines': len(machines),
            'connected': sum(1 for s in statuses if s.get('connected', False)),
            'disconnected': sum(1 for s in statuses if not s.get('connected', False))
        }
