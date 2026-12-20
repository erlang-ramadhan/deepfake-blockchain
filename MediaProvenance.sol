// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Kontrak Utama (Optimized): Packed Storage (2 Slot) + Event-Driven Off-Chain Index
contract MediaProvenanceOptimized {
    // Slot 1: visualFingerprint (32 byte)
    // Slot 2: creator (20 byte) + timestamp (8 byte) + exists (1 byte) = 29 byte
    struct MediaRecord {
        bytes32 visualFingerprint;
        address creator;
        uint64 timestamp;
        bool exists;
    }

    mapping(bytes32 => MediaRecord) private records;

    event MediaRegistered(
        bytes32 indexed sha256Hash,
        bytes32 visualFingerprint,
        address indexed creator,
        uint64 timestamp
    );

    function registerMedia(bytes32 _sha256, bytes32 _fingerprint) external {
        require(!records[_sha256].exists, "Media sudah terdaftar");

        uint64 ts = uint64(block.timestamp);
        records[_sha256] = MediaRecord({
            visualFingerprint: _fingerprint,
            creator: msg.sender,
            timestamp: ts,
            exists: true
        });

        emit MediaRegistered(_sha256, _fingerprint, msg.sender, ts);
    }

    /// @notice Verifikasi O(1) untuk Lapis 1 (SHA-256 langsung) dan validasi bukti Lapis 2
    function verifyBySha256(bytes32 _sha256)
        external
        view
        returns (bool exists, bytes32 visualFingerprint, address creator, uint64 timestamp)
    {
        MediaRecord memory rec = records[_sha256];
        return (rec.exists, rec.visualFingerprint, rec.creator, rec.timestamp);
    }
}

/// @title Kontrak Pembanding (Naive Baseline): String Hex + Array On-Chain
contract MediaProvenanceNaive {
    struct NaiveRecord {
        string sha256Hex;
        string visualFpHex;
        address creator;
        uint256 timestamp;
        bool exists;
    }

    mapping(string => NaiveRecord) private records;
    string[] private allHashes;

    function registerMediaNaive(string calldata _sha256Hex, string calldata _fpHex) external {
        require(!records[_sha256Hex].exists, "Media sudah terdaftar");

        records[_sha256Hex] = NaiveRecord({
            sha256Hex: _sha256Hex,
            visualFpHex: _fpHex,
            creator: msg.sender,
            timestamp: block.timestamp,
            exists: true
        });

        allHashes.push(_sha256Hex);
    }
}
