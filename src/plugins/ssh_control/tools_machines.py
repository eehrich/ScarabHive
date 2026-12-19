"""Machines the agent adds and removes at run time."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from . import machine_store
from .base import SSHControlBase, _flags

logger = logging.getLogger(__name__)


class MachineTools(SSHControlBase):
    """Machines the agent adds and removes at run time."""

    async def add_machine(self, params: dict[str, Any]) -> dict[str, Any]:
        """Dynamically add a new SSH machine to the connection manager.

        Args:
            params: Machine configuration parameters:
                - name: Machine name (required)
                - host: Hostname or IP address (required)
                - port: SSH port (default: 22)
                - username: SSH username (required)
                - auth_method: Authentication method - 'key', 'password', or 'agent' (default: 'key')
                - password: Password for password auth (optional)
                - key_path: Path to SSH private key (optional, default: ~/.ssh/id_rsa)
                - tags: List of tags for grouping (optional)
                - persistent: Save to config file (default: False)
                - max_connections: Max parallel connections (default: 3)

        Returns:
            Dict with success status and machine info
        """
        from .models import MachineConfig

        refused = await _flags(params, {"persistent": False})
        if refused:
            return refused
        status = params.get('_status')

        # Extract and validate required parameters
        name = params.get('name')
        host = params.get('host')
        username = params.get('username')

        if not name or not host or not username:
            error_msg = "Missing required parameters: name, host, and username are required"
            if status:
                await status.error(error_msg)
            return {'success': False, 'error': error_msg}

        # Check for duplicate name
        if name in self.connection_manager.machines:
            error_msg = f"Machine '{name}' already exists"
            if status:
                await status.error(error_msg)
            return {'success': False, 'error': error_msg}

        max_connections = params.get('max_connections', 3)
        if isinstance(max_connections, bool) or not isinstance(max_connections, int) or max_connections < 1:
            # 0 would make every command wait 30 s for a slot, a negative value raises
            error_msg = f"max_connections must be a whole number of at least 1, not {max_connections!r}"
            if status:
                await status.error(error_msg)
            return {'success': False, 'error': error_msg}

        # Send status update
        if status:
            await status.progress(f"Adding machine: {name} ({username}@{host})")

        # Build machine config
        port = params.get('port', 22)
        auth_method = params.get('auth_method', 'key')
        password = params.get('password')
        key_path = params.get('key_path', '~/.ssh/id_rsa')
        tags = params.get('tags', [])
        persistent = params.get('persistent', False)

        try:
            # Create MachineConfig
            machine_config = MachineConfig(
                name=name,
                host=host,
                port=port,
                username=username,
                auth_method=auth_method,
                password=password,
                key_path=key_path,
                tags=tags if isinstance(tags, list) else [],
                max_connections=max_connections
            )

            # Test connection before adding
            if status:
                await status.progress(f"Testing connection: {name}")

            logger.info(f"Testing SSH connection to {name} ({username}@{host}:{port})")

            # Import connection test
            import asyncssh

            from .auth import SSHAuthenticator

            try:
                # Attempt to create a connection
                conn = await asyncio.wait_for(
                    SSHAuthenticator.create_connection(
                        machine_config,
                        self.connection_manager.known_hosts_file,
                        self.connection_manager.strict_host_key_checking
                    ),
                    timeout=10.0
                )

                # Test with simple command; the connection is closed whatever
                # happens -- a test that timed out used to leave it open
                try:
                    result = await asyncio.wait_for(
                        conn.run('echo "Connection test"', check=False),
                        timeout=5.0
                    )
                finally:
                    conn.close()

                if result.exit_status != 0:
                    error_msg = f"Connection test failed: exit code {result.exit_status}"
                    if status:
                        await status.error(error_msg)
                    return {'success': False, 'error': error_msg}

                logger.info(f"Connection test successful for {name}")

            except asyncio.TimeoutError:
                error_msg = (f"Connection timeout for {name}: "
                             f"10 seconds to connect, 5 for the test command")
                if status:
                    await status.error(error_msg)
                return {'success': False, 'error': error_msg}
            except asyncssh.Error as e:
                error_msg = f"SSH connection failed: {e}"
                if status:
                    await status.error(error_msg)
                return {'success': False, 'error': error_msg}
            except Exception as e:
                error_msg = f"Connection test failed: {e}"
                if status:
                    await status.error(error_msg)
                return {'success': False, 'error': error_msg}

            # Add to connection manager
            self.connection_manager.machines[name] = machine_config
            logger.info(f"Added machine '{name}' to connection manager")

            # Persist if requested. What actually HAPPENED is tracked here:
            # the except deliberately does not fail the operation, but the
            # end line and the result used to claim persistence from the
            # requested flag either way.
            config_persisted = False
            config_error: str | None = None
            config_path = machine_store.store_path(self.name)
            if persistent:
                if status:
                    await status.progress(f"Saving to the machine store: {name}")

                # Password and passphrase are deliberately left out -- the
                # store is a plain file, and a key path is a reference while
                # a password is the secret itself.
                stored = {
                    'name': name,
                    'host': host,
                    'port': port,
                    'username': username,
                    'auth_method': auth_method,
                    'max_connections': max_connections,
                }
                if auth_method == 'key':
                    # ALWAYS, including the default path: an entry without it
                    # is read back at the next start and then dies in auth.py
                    # with "Key path required", while occupying the name.
                    # Omitting it was harmless only while nothing read the
                    # file back.
                    stored['key_path'] = key_path
                if tags:
                    stored['tags'] = tags

                # A machine that cannot be restored is not stored at all --
                # see machine_store.unrestorable_reason. Reported here, while
                # the operator is present, instead of failing at the next
                # start with a name that can no longer be re-added.
                config_error = machine_store.unrestorable_reason(stored)
                if config_error:
                    logger.info(f"Not storing '{name}': {config_error}")
                else:
                    try:
                        machine_store.add(self.name, stored)
                        logger.info(f"Stored machine '{name}' in {config_path}")
                        config_persisted = True
                    except Exception as e:
                        config_error = str(e)
                        logger.error(f"Failed to store machine '{name}': {e}", exc_info=True)
                        # Don't fail the operation, just log the error

            # Send completion status
            if persistent and config_persisted:
                where = f", saved to {config_path}"
            elif persistent:
                where = f", NOT stored: {config_error}"
            else:
                where = " (this session only)"
            if status:
                await status.end(
                    f"Added machine: {name} ({username}@{host}:{port}){where}",
                    meta={'machine': name, 'host': host,
                          'persistent': config_persisted}
                )

            return {
                'success': True,
                'machine': name,
                'host': host,
                'port': port,
                'username': username,
                'auth_method': auth_method,
                'tags': tags,
                'persistent': config_persisted,
                'config_error': config_error,
                'message': f"Machine '{name}' added successfully{where}"
            }

        except Exception as e:
            error_msg = f"Failed to add machine: {e}"
            logger.error(error_msg, exc_info=True)
            if status:
                await status.error(error_msg)
            return {'success': False, 'error': error_msg}

    async def remove_machine(self, params: dict[str, Any]) -> dict[str, Any]:
        """Remove a dynamically added SSH machine from the connection manager.

        Args:
            params: Parameters containing:
                - name: Machine name to remove (required)
                - remove_from_config: Also remove from config file if persistent (default: False)

        Returns:
            Dict with success status
        """

        refused = await _flags(params, {"remove_from_config": False})
        if refused:
            return refused
        status = params.get('_status')
        name = params.get('name')
        remove_from_config = params['remove_from_config']

        if not name:
            error_msg = "Missing required parameter: name"
            if status:
                await status.error(error_msg)
            return {'success': False, 'error': error_msg}

        # Check if machine exists
        if name not in self.connection_manager.machines:
            error_msg = f"Machine '{name}' not found"
            if status:
                await status.error(error_msg)
            return {'success': False, 'error': error_msg}

        # Send status update
        if status:
            await status.progress(f"Removing machine: {name}")

        try:
            # Close all connections for this machine
            if name in self.connection_manager.pools:
                logger.info(f"Closing connection pool for '{name}'")
                await self.connection_manager.pools[name].close_all()
                del self.connection_manager.pools[name]

            # Remove from machines dict
            del self.connection_manager.machines[name]
            logger.info(f"Removed machine '{name}' from connection manager")

            # Remove from the store if requested. Same as add_machine: what
            # the end line reports is what HAPPENED, not what was asked for.
            config_removed = False
            config_error: str | None = None
            config_path = machine_store.store_path(self.name)
            if remove_from_config:
                if status:
                    await status.progress(f"Removing from the machine store: {name}")

                try:
                    config_removed = machine_store.remove(self.name, name)
                    if config_removed:
                        logger.info(f"Removed machine '{name}' from {config_path}")
                    else:
                        # Not an error: a machine from config/agents/*.yaml was
                        # never in the store, and saying so beats claiming a
                        # removal that did not happen.
                        config_error = f"'{name}' is not in {config_path}"
                except Exception as e:
                    config_error = str(e)
                    logger.error(f"Failed to remove '{name}' from the store: {e}", exc_info=True)
                    # Don't fail the operation, just log the error

            # Send completion status
            if remove_from_config and config_removed:
                where = f", deleted from {config_path}"
            elif remove_from_config:
                where = f", NOT deleted from the store: {config_error}"
            else:
                where = " (this session only)"
            if status:
                await status.end(
                    f"Removed machine: {name}{where}",
                    meta={'machine': name, 'removed_from_config': config_removed}
                )

            return {
                'success': True,
                'machine': name,
                'removed_from_config': config_removed,
                'config_error': config_error,
                'message': f"Machine '{name}' removed successfully{where}"
            }

        except Exception as e:
            error_msg = f"Failed to remove machine: {e}"
            logger.error(error_msg, exc_info=True)
            if status:
                await status.error(error_msg)
            return {'success': False, 'error': error_msg}
