//! Unit & integration tests verifying Anchor v2 (Pinocchio) runtime compatibility:
//! 1. SIMD-0321 `r2` register (`MM_INPUT_START + ix_data_offset`)
//! 2. `sol_curve_validate_point` (`CURVE25519_EDWARDS = 0`, 159 CU)
//! 3. `SystemInstruction::CreateAccountAllowPrefund` (discriminator 13)
//! 4. `sol_log_data` Agave-exact `"Program data: <base64>"` log formatting

use lean_svm_jit::{
    builtins::{execute_builtin, SYSTEM_PROGRAM_ID},
    crypto::{find_program_address, murmur3_32},
    jit::{ExitCode, JitContext, JitRegion},
    memory::{serialize_parameters, InvokeAccount, RuntimeAccount, MM_INPUT_START},
    syscalls::{syscall_trampoline, ClockData, RentData, SyscallState},
};

#[test]
fn simd_0321_ix_data_offset_matches_solana_input_layout() {
    let pid = [0xABu8; 32];
    let ix_data = [0x11u8, 0x22, 0x33, 0x44, 0x55];
    let accs = vec![InvokeAccount {
        key: [0x01u8; 32],
        is_signer: true,
        is_writable: true,
        account: RuntimeAccount {
            lamports: 1_000_000,
            data: vec![7u8; 13],
            owner: SYSTEM_PROGRAM_ID,
            executable: false,
            rent_epoch: 0,
        },
    }];

    let ser = serialize_parameters(&pid, &accs, &ix_data);
    let off = ser.ix_data_offset;
    assert!(off >= 8);
    let encoded_len = u64::from_le_bytes(ser.buffer[off - 8..off].try_into().unwrap()) as usize;
    assert_eq!(encoded_len, ix_data.len());
    assert_eq!(&ser.buffer[off..off + ix_data.len()], &ix_data);
    assert_eq!(&ser.buffer[off + ix_data.len()..], &pid);
}

#[test]
fn sol_curve_validate_point_edwards_valid_and_off_curve_pda() {
    let pid = [0x42u8; 32];
    let (pda_off_curve, _bump) = find_program_address(&[b"protocol-config"], &pid).unwrap();
    // Canonical Ed25519 identity point: y = 1, sign = 0 -> [1, 0, ..., 0]
    let mut on_curve_identity = [0u8; 32];
    on_curve_identity[0] = 1;

    let mut guest_mem = vec![0u8; 64];
    guest_mem[0..32].copy_from_slice(&on_curve_identity);
    guest_mem[32..64].copy_from_slice(&pda_off_curve);

    let mut ser = serialize_parameters(&pid, &[], &[]);
    let mut caller_accs = Vec::new();
    let mut logs = Vec::new();
    let mut ret_data = ([0u8; 32], Vec::new());
    let mut cpi_noop = |_pid: &[u8; 32],
                        _data: &[u8],
                        _metas: &[([u8; 32], bool, bool)],
                        _signers: &[[u8; 32]],
                        _accs: &mut [InvokeAccount],
                        _cu: &mut i64,
                        _logs: &mut Vec<String>,
                        _ret: &mut ([u8; 32], Vec<u8>),
                        _depth: usize|
     -> Result<(), u64> { Ok(()) };

    let mut state = SyscallState {
        program_id: pid,
        clock: ClockData::default(),
        rent: RentData::default(),
        logs: &mut logs,
        return_data: &mut ret_data,
        caller_accounts: &mut caller_accs,
        ser_input: &mut ser,
        cpi_cb: &mut cpi_noop,
        stack_height: 1,
        custom_error: None,
        heap_pos: 0,
    };

    let mut ctx = JitContext::default();
    ctx.cu_remaining = 10_000;
    ctx.regions[1] = JitRegion {
        vaddr: MM_INPUT_START,
        len: guest_mem.len() as u64,
        host_ptr: guest_mem.as_mut_ptr() as u64,
        writable: 1,
    };
    ctx.user_data = &mut state as *mut SyscallState<'_> as *mut std::ffi::c_void;
    ctx.syscall_hash = murmur3_32(b"sol_curve_validate_point") as u64;

    // 1. On-curve point returns 0 and consumes exactly 159 CU
    ctx.regs[1] = 0; // CURVE25519_EDWARDS
    ctx.regs[2] = MM_INPUT_START;
    let halt = unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) };
    assert_eq!(halt, 0);
    assert_eq!(ctx.regs[0], 0);
    assert_eq!(ctx.cu_remaining, 10_000 - 159);

    // 2. Off-curve PDA returns 1 and consumes exactly 159 CU
    ctx.regs[1] = 0;
    ctx.regs[2] = MM_INPUT_START + 32;
    let halt = unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) };
    assert_eq!(halt, 0);
    assert_eq!(ctx.regs[0], 1);
    assert_eq!(ctx.cu_remaining, 10_000 - 318);
    assert_eq!(ctx.exit_code, ExitCode::Ok as u32);
}

#[test]
fn create_account_allow_prefund_disc_13_semantics() {
    let owner = [0x99u8; 32];
    let make_ix = |lamports: u64, space: u64| {
        let mut d = Vec::with_capacity(52);
        d.extend_from_slice(&13u32.to_le_bytes());
        d.extend_from_slice(&lamports.to_le_bytes());
        d.extend_from_slice(&space.to_le_bytes());
        d.extend_from_slice(&owner);
        d
    };

    // Case 1: Prefunded PDA receiving top-up from funder (`accounts = [to, from]`)
    let mut accs = vec![
        InvokeAccount {
            key: [0x10u8; 32],
            is_signer: true,
            is_writable: true,
            account: RuntimeAccount {
                lamports: 500_000, // pre-funded!
                data: vec![],
                owner: SYSTEM_PROGRAM_ID,
                executable: false,
                rent_epoch: 0,
            },
        },
        InvokeAccount {
            key: [0x20u8; 32],
            is_signer: true,
            is_writable: true,
            account: RuntimeAccount {
                lamports: 5_000_000,
                data: vec![],
                owner: SYSTEM_PROGRAM_ID,
                executable: false,
                rent_epoch: 0,
            },
        },
    ];
    execute_builtin(&SYSTEM_PROGRAM_ID, &mut accs, &make_ix(1_000_000, 104)).unwrap();
    assert_eq!(accs[0].account.lamports, 1_500_000);
    assert_eq!(accs[1].account.lamports, 4_000_000);
    assert_eq!(accs[0].account.data.len(), 104);
    assert_eq!(accs[0].account.owner, owner);

    // Case 2: Already fully pre-funded (`lamports == 0`, only `accounts = [to]` passed)
    let mut solo = vec![InvokeAccount {
        key: [0x30u8; 32],
        is_signer: true,
        is_writable: true,
        account: RuntimeAccount {
            lamports: 2_000_000,
            data: vec![],
            owner: SYSTEM_PROGRAM_ID,
            executable: false,
            rent_epoch: 0,
        },
    }];
    execute_builtin(&SYSTEM_PROGRAM_ID, &mut solo, &make_ix(0, 64)).unwrap();
    assert_eq!(solo[0].account.lamports, 2_000_000);
    assert_eq!(solo[0].account.data.len(), 64);
    assert_eq!(solo[0].account.owner, owner);

    // Case 3: Reject already-initialized account
    assert!(execute_builtin(&SYSTEM_PROGRAM_ID, &mut solo, &make_ix(0, 64)).is_err());

    // Case 4: Reject missing signer on `to`
    let mut unsigned = vec![InvokeAccount {
        key: [0x40u8; 32],
        is_signer: false,
        is_writable: true,
        account: RuntimeAccount::default(),
    }];
    assert!(execute_builtin(&SYSTEM_PROGRAM_ID, &mut unsigned, &make_ix(0, 32)).is_err());
}

#[test]
fn sol_log_data_emits_agave_base64_program_data_log() {
    let pid = [0x55u8; 32];
    let chunk0 = b"hello"; // "aGVsbG8="
    let chunk1 = b"sol!";  // "c29sIQ=="

    // Guest memory layout: [0..32] = 2 SolBytes headers (ptr, len), [32..37] = chunk0, [40..44] = chunk1
    let mut guest_mem = vec![0u8; 64];
    let p0 = MM_INPUT_START + 32;
    let p1 = MM_INPUT_START + 40;
    guest_mem[0..8].copy_from_slice(&p0.to_le_bytes());
    guest_mem[8..16].copy_from_slice(&(chunk0.len() as u64).to_le_bytes());
    guest_mem[16..24].copy_from_slice(&p1.to_le_bytes());
    guest_mem[24..32].copy_from_slice(&(chunk1.len() as u64).to_le_bytes());
    guest_mem[32..37].copy_from_slice(chunk0);
    guest_mem[40..44].copy_from_slice(chunk1);

    let mut ser = serialize_parameters(&pid, &[], &[]);
    let mut caller_accs = Vec::new();
    let mut logs = Vec::new();
    let mut ret_data = ([0u8; 32], Vec::new());
    let mut cpi_noop = |_pid: &[u8; 32],
                        _data: &[u8],
                        _metas: &[([u8; 32], bool, bool)],
                        _signers: &[[u8; 32]],
                        _accs: &mut [InvokeAccount],
                        _cu: &mut i64,
                        _logs: &mut Vec<String>,
                        _ret: &mut ([u8; 32], Vec<u8>),
                        _depth: usize|
     -> Result<(), u64> { Ok(()) };

    let mut state = SyscallState {
        program_id: pid,
        clock: ClockData::default(),
        rent: RentData::default(),
        logs: &mut logs,
        return_data: &mut ret_data,
        caller_accounts: &mut caller_accs,
        ser_input: &mut ser,
        cpi_cb: &mut cpi_noop,
        stack_height: 1,
        custom_error: None,
        heap_pos: 0,
    };

    let mut ctx = JitContext::default();
    ctx.cu_remaining = 10_000;
    ctx.regions[1] = JitRegion {
        vaddr: MM_INPUT_START,
        len: guest_mem.len() as u64,
        host_ptr: guest_mem.as_mut_ptr() as u64,
        writable: 1,
    };
    ctx.user_data = &mut state as *mut SyscallState<'_> as *mut std::ffi::c_void;
    ctx.syscall_hash = murmur3_32(b"sol_log_data") as u64;
    ctx.regs[1] = MM_INPUT_START;
    ctx.regs[2] = 2;

    let halt = unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) };
    assert_eq!(halt, 0);
    assert_eq!(ctx.regs[0], 0);
    // Exact Agave 4.x cost: 100 + 2*100 + (5 + 4) = 309 CU
    assert_eq!(ctx.cu_remaining, 10_000 - 309);
    assert_eq!(logs, vec!["Program data: aGVsbG8= c29sIQ==".to_string()]);
}
