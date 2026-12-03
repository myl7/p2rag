import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createDecipheriv, createHash } from 'node:crypto';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

const [dealer, owner] = process.argv.slice(2).map(p => path.resolve(p));
assert(dealer && owner, 'pass p2rag_dealer and p2rag_owner executable paths');
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'p2rag-owner-'));
const N = 64, m = 1024, L = 128;
const dealerSeed = '0102030405060708090a0b0c0d0e0f10';
const ownerSeed = '5152535455565758595a5b5c5d5e5f60';
const otherSeed = '7172737475767778797a7b7c7d7e7f80';
const d = path.join(root, 'dealer-output');
const capability = path.join(root, 'owner-mask.bin');
const read = p => fs.readFileSync(p);
const list = p => fs.readdirSync(p).sort();
const hash = p => createHash('sha256').update(read(p)).digest('hex');
function run(bin, args, expected = 0) {
    const result = spawnSync(bin, args, { encoding: 'utf8' });
    assert.equal(result.status, expected, `${bin} ${args.join(' ')}\n${result.stderr}`);
    return result;
}
function dealerFiles() {
    return ['public.bin', 'dealer/dealer.bin', 's0/B.bin', 's1/B.bin']
        .map(p => [p, hash(path.join(d, p))]);
}
function checkShares(out) {
    const x = read(path.join(out, 'owner/X.bin'));
    const e = read(path.join(out, 's0/E.bin'));
    const b0 = read(path.join(d, 's0/B.bin'));
    const b1 = read(path.join(d, 's1/B.bin'));
    assert.deepEqual(e, read(path.join(out, 's1/E.bin')));
    assert.equal(x.length, N * m * 8);
    for (let i = 0; i < x.length; i += 8)
        assert.equal(BigInt.asUintN(64, e.readBigUInt64LE(i) + b0.readBigUInt64LE(i) +
            b1.readBigUInt64LE(i)), x.readBigUInt64LE(i));
    assert.deepEqual(list(out), ['owner', 'public.bin', 's0', 's1']);
    for (const party of [0, 1])
        assert.deepEqual(list(path.join(out, `s${party}`)), ['E.bin', 'K.bin', 'store.bin']);
    assert.deepEqual(read(path.join(out, 'public.bin')), read(path.join(d, 'public.bin')));
    assert.equal(fs.statSync(path.join(out, 'owner')).mode & 0o777, 0o700);
    return x;
}
try {
    run(dealer, ['prepare', '--dir', d, '--owner-mask', capability, '--N', String(N),
        '--m', String(m), '--L', String(L), '--seed', dealerSeed]);
    assert.deepEqual(list(d), ['dealer', 'public.bin', 's0', 's1']);
    assert.deepEqual(list(path.join(d, 'dealer')), ['dealer.bin']);
    for (const party of [0, 1]) assert.deepEqual(list(path.join(d, `s${party}`)), ['B.bin']);
    assert.equal(read(path.join(d, 'dealer/dealer.bin')).length, 36);
    assert.equal(fs.statSync(capability).mode & 0o777, 0o600);
    assert.deepEqual(read(capability).subarray(0, 100), read(path.join(d, 'public.bin')));
    const before = dealerFiles();
    const capBefore = hash(capability);
    for (const [name, seed] of [['synthetic', ownerSeed], ['other-owner', otherSeed]]) {
        const out = path.join(root, name);
        run(owner, ['setup', '--dir', out, '--mask', capability, '--seed', seed]);
        checkShares(out);
        assert.deepEqual(read(path.join(out, 'owner/seed.bin')), Buffer.from(seed, 'hex'));
    }
    for (const file of ['owner/X.bin', 's0/K.bin', 's1/K.bin', 's0/store.bin'])
        assert.notEqual(hash(path.join(root, 'synthetic', file)), hash(path.join(root, 'other-owner', file)));

    const emb = Buffer.alloc(12 + N * m * 4);
    emb.write('P2RF');
    emb.writeUInt32LE(N, 4);
    emb.writeUInt32LE(m, 8);
    const docs = [];
    for (let j = 0; j < N; j++) {
        emb.writeFloatLE(1, 12 + (j * m + j) * 4);
        docs.push({ id: `owner-document-${j}`, text: `private owner text ${j}` });
    }
    const embPath = path.join(root, 'emb.raw'), docsPath = path.join(root, 'docs.jsonl');
    fs.writeFileSync(embPath, emb);
    fs.writeFileSync(docsPath, docs.map(doc => JSON.stringify(doc)).join('\n') + '\n');
    const imported = path.join(root, 'imported');
    run(owner, ['import', '--dir', imported, '--mask', capability, '--emb', embPath,
        '--docs', docsPath, '--seed', ownerSeed]);
    const x = checkShares(imported);
    const map = read(path.join(imported, 'owner/owner_map.jsonl')).toString().trim().split('\n').map(JSON.parse);
    const k0 = read(path.join(imported, 's0/K.bin')), k1 = read(path.join(imported, 's1/K.bin'));
    const store = read(path.join(imported, 's0/store.bin'));
    assert.deepEqual(store, read(path.join(imported, 's1/store.bin')));
    assert.equal(new Set(map.map(row => row.id)).size, N);
    for (let j = 0; j < N; j++) {
        assert.equal(map[j].j, j);
        const original = Number(map[j].id.split('-').at(-1));
        for (let t = 0; t < m; t++)
            assert.equal(x.readBigUInt64LE((j * m + t) * 8), t === original ? 65536n : 0n);
        const key = Buffer.alloc(16), nonce = Buffer.alloc(12);
        for (const offset of [0, 8]) key.writeBigUInt64LE(BigInt.asUintN(64,
            k0.readBigUInt64LE(j * 16 + offset) + k1.readBigUInt64LE(j * 16 + offset)), offset);
        nonce.writeBigUInt64LE(BigInt(j));
        const row = store.subarray(j * (L + 16), (j + 1) * (L + 16));
        const decipher = createDecipheriv('aes-128-gcm', key, nonce);
        decipher.setAuthTag(row.subarray(L));
        const plaintext = Buffer.concat([decipher.update(row.subarray(0, L)), decipher.final()]);
        const total = plaintext.readUInt32LE(0), idLen = plaintext.readUInt32LE(4);
        assert.equal(plaintext.subarray(8, 8 + idLen).toString(), docs[original].id);
        assert.equal(plaintext.subarray(8 + idLen, total).toString(), docs[original].text);
    }
    assert.deepEqual(dealerFiles(), before);
    assert.equal(hash(capability), capBefore);
    for (const [file] of before) {
        const data = read(path.join(d, file));
        assert(!data.includes(Buffer.from(ownerSeed, 'hex')));
        assert(!data.includes(Buffer.from('private owner text')));
    }
    run(owner, ['setup', '--dir', imported, '--mask', capability], 1);
    const shortMask = path.join(root, 'short-mask.bin');
    fs.writeFileSync(shortMask, read(capability).subarray(0, 100));
    const invalid = path.join(root, 'invalid-owner');
    run(owner, ['setup', '--dir', invalid, '--mask', shortMask], 1);
    assert(!fs.existsSync(invalid));
    const legacy = Buffer.alloc(72);
    legacy.writeUInt32LE(0x53443250);
    fs.writeFileSync(path.join(d, 'dealer/dealer.bin'), legacy);
    const failure = run(dealer, ['material', '--dir', d, '--N', '512', '--k', '16'], 1);
    assert.match(failure.stderr, /bad dealer secrets file/);
    console.log('owner setup/import separation, E+B=X, document decryption, input binding and legacy rejection passed');
} finally {
    fs.rmSync(root, { recursive: true, force: true });
}
