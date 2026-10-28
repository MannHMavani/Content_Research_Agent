import pytest
from unittest.mock import AsyncMock, patch
from fastapi import HTTPException
from backend.routers.ingestion_router import upload_file, get_files

@pytest.mark.asyncio
async def test_upload_file_authorization_bypass_remediation():
    """Verify that unauthorized access to a conversation is rejected (IDOR prevention)."""
    with patch("backend.routers.ingestion_router.verify_conversation_owner", new_callable=AsyncMock) as mock_verify:
        # Simulate unauthorized access (user attempts to upload to conversation they don't own)
        mock_verify.return_value = False
        
        current_user = {"workspace_id": 123}
        mock_file = AsyncMock()
        mock_file.filename = "test.txt"
        
        with pytest.raises(HTTPException) as exc:
            await upload_file(
                background_tasks=AsyncMock(),
                file=mock_file,
                conversation_id=999,
                current_user=current_user
            )
        assert exc.value.status_code == 403
        assert "Access denied" in exc.value.detail

@pytest.mark.asyncio
async def test_get_files_authorization_remediation():
    """Verify that retrieval of files from unauthorized conversations is rejected."""
    with patch("backend.routers.ingestion_router.verify_conversation_owner", new_callable=AsyncMock) as mock_verify:
        mock_verify.return_value = False
        
        current_user = {"workspace_id": 123}
        
        with pytest.raises(HTTPException) as exc:
            await get_files(conversation_id=999, current_user=current_user)
        assert exc.value.status_code == 403

@pytest.mark.asyncio
async def test_upload_file_happy_path():
    """Verify legitimate upload works when ownership is verified."""
    with patch("backend.routers.ingestion_router.verify_conversation_owner", new_callable=AsyncMock) as mock_verify, \
         patch("backend.routers.ingestion_router.create_document_task", new_callable=AsyncMock) as mock_create_task, \
         patch("backend.routers.ingestion_router.os.makedirs"), \
         patch("builtins.open", create=True):
        
        mock_verify.return_value = True
        mock_create_task.return_value = 1
        
        current_user = {"workspace_id": 1}
        mock_file = AsyncMock()
        mock_file.filename = "safe.txt"
        
        response = await upload_file(
            background_tasks=AsyncMock(),
            file=mock_file,
            conversation_id=10,
            current_user=current_user
        )
        
        assert response["message"] == "File upload accepted and processing in background"
        assert response["data"]["task_id"] == 1
        mock_verify.assert_called_once_with(10, 1)

@pytest.mark.asyncio
async def test_workspace_identity_missing():
    """Verify that requests fail if workspace_id is absent from JWT."""
    current_user = {"sub": "user1"} # Missing workspace_id
    mock_file = AsyncMock()
    
    with pytest.raises(HTTPException) as exc:
        await upload_file(
            background_tasks=AsyncMock(),
            file=mock_file,
            conversation_id=1,
            current_user=current_user
        )
    assert exc.value.status_code == 401
    assert "Workspace identity" in exc.value.detail