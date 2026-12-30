// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
/// Append-only audit log: full record in the event log, its hash in contract storage.
contract AuditLog {
    bytes32[] public commitments;
    event Audited(uint256 indexed id, address indexed gateway, bytes record);
    function append(bytes calldata record) external returns (uint256 id) {
        id = commitments.length; commitments.push(keccak256(record)); emit Audited(id, msg.sender, record);
    }
    function verify(uint256 id, bytes calldata record) external view returns (bool) { return commitments[id] == keccak256(record); }
}
