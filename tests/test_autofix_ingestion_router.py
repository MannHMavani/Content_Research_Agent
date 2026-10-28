import pytest
import os
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi import HTTPException
from backend.routers.ingestion_router import delete_file, upload_file
from backend.config.settings import settings

@pytest.mark.asyncio
async def test_path_traversal_prevention():
    """Verify that path traversal attempts are blocked."""
    mock_user = {"workspace_id": 1}
    # Attempting to access sensitive files outside UPLOAD_DIR
    malicious_filename = "../../../etc/passwd"
    
    with pytest.raises(HTTPException) as exc:
        await delete_file(filename=malicious_filename, current_user=mock_user)
    assert exc.value.status_code == 403

@pytest.mark.asyncio
async def test_delete_file_happy_path():
    """Verify legitimate file deletion works within bounds."""
    mock_user = {"workspace_id": 1}
    safe_filename = "test_doc.txt"
    
    with patch("backend.routers.ingestion_router.os.path.abspath") as mock_abs:
        with patch("backend.routers.ingestion_router.anyio.to_thread.run_sync", new_callable=AsyncMock) as mock_run:
            with patch("backend.routers.ingestion_router.delete_document_chunks", new_callable=AsyncMock) as mock_db:
                # Setup mock path validation
                mock_abs.side_effect = lambda p: p
                mock_run.return_value = True
                mock_db.return_value = 5
                
                result = await delete_file(filename=safe_filename, current_user=mock_user)
                assert "Successfully removed" in result["message"]

@pytest.mark.asyncio
async def test_upload_file_non_blocking_io():
    """Verify I/O is offloaded to thread to prevent event loop starvation."""
    mock_file = MagicMock()
    mock_file.filename = "test.pdf"
    mock_user = {"workspace_id": 1}
    
    with patch("backend.routers.ingestion_router.anyio.to_thread.run_sync", new_callable=AsyncMock) as mock_run:
        with patch("backend.routers.ingestion_router.create_document_task", new_callable=AsyncMock):
            with patch("backend.routers.ingestion_router.verify_conversation_owner", new_callable=AsyncMock) as mock_auth:
                mock_auth.return_value = True
                
                await upload_file(background_tasks=MagicMock(), file=mock_file, current_user=mock_user)
                
                # Check that run_sync was called for file operations
                assert mock_run.called
                # Ensure os.makedirs was called via run_sync
                assert mock_run.call_args[0][0] == os.makedirs

def test_no_backdoor_exists():
    """Assert that the routes list does not contain any hidden/unsafe debug endpoints."""
    from backend.routers.ingestion_router import router
    paths = [route.path for route in router.routes]
    assert "/admin/reset" not in paths
    assert "/eval" not in paths

@pytest.mark.asyncio
async def test_empty_filename_rejected():
    """Ensure malformed inputs are handled."""
    mock_user = {"workspace_id": 1}
    with pytest.raises(HTTPException) as exc:
        await delete_file(filename="  ", current_user=mock_user)
    assert exc.value.status_code == 400