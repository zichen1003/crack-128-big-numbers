"""Fast prime factorisation of up to 128 integers below 2^62.

Strategy, cheapest test first:
  * gcd against primorial chunks (product of the primes up to 30000,
    split into ~8kbit chunks embedded below as hex) strips every
    prime factor <= 30000 in a handful of C-level gcd calls;
  * a deterministic Miller-Rabin test (base sets tiered by size, the
    7-base set proven for < 2^64 at the top) decides primality of
    what is left;
  * perfect squares and cubes are split directly with isqrt / a
    float cube root verified in integers, and 32 Fermat steps catch
    factor pairs that sit close together;
  * anything else is split with Pollard's rho (Brent cycle search,
    gcd batched every 128 steps, the product reduced mod n every
    16 steps), retrying with the next polynomial constant if a run
    collapses to n itself.  Rho work for several numbers at once is
    batched: one Brent walk modulo the product of up to 8 of them
    advances every walk simultaneously (residues mod the product
    reduce to the residues mod each factor), and a gcd against the
    product tells which numbers have split.
Results are cached per distinct input value and sorted ascending.
"""
import os
from math import gcd, isqrt

# Primorial chunks: products of consecutive primes up to 30000.
_CHUNK_HEX = (
    "262af01f3648722b3f74d7ad98c2c516afd847b1ef36681d88c8a267db62ddad67a70c8056653695185f2f0937744d6ab86da6f3d760dd2057461b788ec88e715f21c1b783e408b0f16ed7659eaf90bff6d1c2406a317e5f1bec5027639d1c9ae46ae37e75a64a39b0659b20edf3e37f0c6ad2796bb7a50cd2ec9ce73a3d560d09f74f6058dc7516585fd70d5d96e357d70ad3134c9b0416c60c6e9927cdc5c225b2db5243e27de1fd743d3176eabbb0795d92d16d54c730bc3239d673f37b7e7dd96df8131a822600fc4671bf7c8124b39d78cdef30f15b29caee8fa3e87b7c7e578bfe0b2affee22673e01617bce281bd6d52a9f2c9439e0c51321b96011463efab322dc963baf11dc6d182e43e7e00f6dc90cd33df130ad1ada95dbf98de0cfc3e8fa005977b0cd6630a6f687b9efdb65b88a56148beca064359f9f3e2bedcdf86393c0c9477dd644bafca1427ad73c12af01146fee7c8574fb056bde80ca74c4e8cab624018a74beb1060db09048e519f1be604d29af45d3f0e7bd32097e9c64c3a1bd9791375f071cfad0098e3c636163a1e0b08a2bb415a439b872303a050a7562d11700cf357852896fb2b8581be532199296c4af7ab83068a9c7ee8201b5643a135acf3619995306b554a2ddc0a7dceacb61ecaf8f857ad7f5dda0c7788d9279be5d497e745bf83116fc59e58fb98d2cf364afcd690e4b630a50bd5808224f03f6bb681242b8877cd8e0cf1ab7ffba13c87922e143a2ffb4152c20d1eb2ed07292cf862c6aede0ddcd96265eed26b5c5718647eae32802dd0f9054aef30f2f6ee2f42c146357ac275f28c7af5f9aaa52e85029128ffa14cae574d63ec1cfbdba812e71bf4a8a1c46df63467f5fb59f91629dab2755e4814ab3093e335cb92827ba01d0bbe938a661c1ba6d520636ba6ea3a6b8fd5dedc2758bcfda08065ffc7aea152f84df76beac03234ab8397cc685d551f3249b0e2fb2394fdb602060fcfb75348956f12317640e5d59ae12a857f32cdc04e26541725291071c338fc932ae25449d5070500c6de46bb450e08562d7184ba06627417106ae9e18b9b3119d78837cb5fa7b28aa028a35ebcdf04a69536425815f7d44a27ce9db64e5ea927480586ed1c535b08504842bd4b54140c2860d13acde54e4851756bab54f2fa694f5c41dfcd70fc541c31c57a2ae28b03baf3f05113190ae9a38567a69f942caf0515086294b1cf4be7765d41e84ba1c0d983b4c8c89597229005eb768b112f7c0f2542be0a676116a1e3d238af0b244a579977c6e0f8a832b078fd078bd23c90edba6cfe7a1e71cc9f7e23057eaf3cde1a11579b3020c5d46b7a23e8c5b2777c77de467487387712191e7b50b03624dd79e65f227be767d990daf990dba2693014b3ee33290abf2c8795120e85f56b5fe65c87bb8325c05e34fbcae69f6",
    "3769f4789134d0b1de3cff199b51c38a4f38c2843b6e341f7b0eafcc22cfc30feaf532774e4a9b48438615c8070e628fb8d9c8858e43c77962de9a433fb389d1bc5af91d418eeb9be7515f9c73c27427da9c07715e09cf3bbfaa3acb8738db7e2fe01ad32e959afb3d044d357b35d2bf6969151897f97c8ca538297a243fb683c16263dce806e6c0577fe0665a383f8593639b51ae39b3aef0d2ceef2c33a16349d3863fd9c0fdd160f4f86adc15336323cafd62e1eae252f2c033d0ecdfc23d317ab5003e72c4630a35defb59bf148fef383c856a8d019bd9cdbaaef8b867fe455fffc52113633b5f278494dff5839adc2e21905a46f8e9828e10ad68ddb990241ee54ccd45aa15feada1e4d9294dcd1a858b8354b6163a9633ee130d90a9993dfd39438bc50f0320b7f9981229fee7f80aa26778cee812840e837d4c1ae539abb6197796e485796c49d5c519caef6283852e42e6d363a4a397c989f5aa2f910213de544bfbc789eaeb1c10d32155b01be0cc686d695532fcf88550703391dbd565cfe7ea4b7c2192f3f019cb0abfddad282924dd236c3d2afc889802411f42b08a2523443e573b54c24790b2de837d21cfbce12497a378c3af2fbd16548414a5ca19f03b4adbd0dc858602bb0c6a92e2ea96524aaa91b64a43bc9b237e8cff917957c9484cb00076a0b255d7cdb4bb386ada3a8a74bc5df0e3741e7f3d8af77dd74e041b1e8c63c6a66f428fd94ab488bbfe4397da8d1044faab70f7f95b5854660db40a9003f34f4a90e6eaef1a21c19330c2579d2db9c6bfcd9fb471860143fc9c1a9dafaa5152419d9d44fc5113972979d23ca284efe4c235f1163fbd97f8fe2b7cb71438efc0bc17c634c7d7309280f34194e74c9a71d6547139fd0feb65479d623ba775c0ba10296bd56bf7c3c57d4193665e61a7165a975d1841139236c0c0285504c5d7192b90e6a1735e161b97945aaa3c98f7f12da2a5c155c0aa65bd1f2d1e7ae9c93fc26fd1943cc920b99487df1e6a9dad3c874521e2ee5d48010d477c30455a3b2e7d4dcc7171a539026b4928fe9ca548e9f36e73ce6df7408ed5d4eb2dee7527b7aeb1ed5201c0c162f2e24d21af451a9bb93cf4ee99ccd82176b77e758eddf975c66d0be02336ea2232d6d2dda4056ff15b20e1d9c3c82e51d7ff50adae96d777e92cfe6b4d0a12afdcbca71d2d449e55804edaa0b0a09441feeb2f3367b8f1aa27403ac6f71470f8eeb01306e17d81f8d54906be4632b613d4d43d9e4fc92979b517b787094a241815872590bbfc464a84abe63cd0d56f6bfe81ff0d6c58766608eeaf989e1b8d0d66f2b402a2fbb3fe7115aefc432306f73643b689a1c7b033c86e0904b572c7ab5e6be8b255dc4e505325a517d92aa99f76948f4c36a5d7aa1859a17f30b29f50bab90c91775f8e67bccb721f9b812b",
    "1daabb9f709a9605b6b0f8cfb5baefe3df61d2e1049b27cecffd8176972e4e98e8c1f452a4014a022e940d5ae7fa93b8ec41217d87e9c08c244b94b5fdc92242196a4a66b172dea116ff8ec23f6637c4ab545ad2575c8422e63f67161d1a77efb144ecf9f243d0652ad8c2ae9fd7ebcf0be4e24df05bed0b67bc3492bcacddf90ec90efe8aae62409352e00e503e84b6aee67ea4b086a93f7f54f5cd4b55c3d7f47cea0b48e63039adec1534adc6c4d6b124e4369ccd265536ff31bcae6303b44fb8d16ac7ce64545f179c9788fdb05d8f3bc5fa341b00903ac1d1fcf083a365437ff4f3784f0ab86034a06ffcddfc2942f87590eb3107d8391e77e7ffe6346af5c1de63d019a8b3b6c8de48902bf57db08facbd7489e10190b51a404c383420a037950ca03df502739d381cc52015d4160cb4537ffc58dd58e80a3d60d9b8fd9e1b29d69270344f9c24fb4a6a8e9542dc96908b19494a025a99f337c836422d728743e4d149fbdb24b8169642a0e406b3aa2cc1abf4877847bc611865806276e5b5f5116e39b3217108265bcf23de5de1d58e26b6a3f6f2b00f78aa3189bf40534a2496465c2a48040ab6b4b21d5f5afe1fc861d9dd824c8e4effb9889df0c40c798e14fafd365c1f4857574398ad184c37219d3fe1a1a0ead46b4bcc95e3116c5df761bfc3995b34c3bfac2f639515a563d08ec05e1af454d0e3c00fc6fbb72197ffcaea8885c9e4322c84c6f147b65a6fa5e021d745dd84deb141ec743f3fbaf9ef5abfb6b78702e27f5d620b1edd581f9118613b0b166daa498c435415a1eed822ba5d5ee460005739901c9712403a42828061b3fab552c6e22be1182faf9e7c0c78475b181d8f12159e07ca5d0dd0d7ffe8f427b1ae70ce4b4d1e108c3860bef06ce9e73bc01472b6120cc1294088da82f1391e99b9bcc8a7c441d07f543f2e772348df3bcbcc4671c329aa11cc95067544090629e411b9b07c4007ca8bc3e1120abbb9edcc3cc0121c0194a0e3e022faa2c22efa999982f6ddb023790eef9ac1e6ca8e3f8292aa1451c86c4ab04abd35561bd43a2278a18034636d7bd5a234001ea618921870ad2866d185e46ebafd3ffda2a5b5c6a62836490bedbee5490dd974fcefd05d6175e40bf8cadfaf573a8e9903b17fce5ce8e85f92b9d91457d4e58de5b1f70aa9f71405e4bd2c9c2977616ac80219f0e54e0bd797689458e6ece5e0411d32fd00fa756f88b7d1d964685e280d5575e1c9f25f8afd65788cbdd520c88f907e6cab65ccdcc4580edc4eb857baad919b1bdc54971e018da7d97cf7da905d27913c0902e70445264f1af71bd431de87a9b70520c49f4a50d3ea49394ddba12acf25667cbcf82a27650224e14f6d05241990c341003ffbaa412265ea78e37264294679145dcce3ffd1bfc6041a4200a9c645aabbf7eac5f49f",
    "232d6cf395bb60c0edf7725ceb5195253a583693baf62e360b3771162cdb0525cce3596fbebce3bc13883a4fb2e4df3f46db570db651c99c7c26bbf3a8dc1d926281d6711a6b92dfaa4717340caba34a487909eeb27f82f18b150553efdac7b2de20a554528688d1f45ab7ce83289baa59330a86d8cce5be72f6a346f9575699d1f6431adff05e5c92215a6d32a28c70133284edbfe47bdfc3560f4b6037ee98de7f0f206e27d50b3e8b29858e74126ba24ef6ac8f33d9a964ca8319911698ce0569a077a113551eab625efd917802360e1e84c7805a84d2cbf53b0031d6d4ef61607bcd43800158bbd12ed7430a4e5ac687ce7edf6ef6265ef3ca93437c1c120d3a8f158fc922b32f1e66de42bfec40968d94c6d761183806d3b32e567eb19e7be644ca9da6ec0c03cea9955374c82426c3ec843d7d648beb73ddf58d6d7f31ed954326d73d3d1d5220cfcf072c482a5214c06b4b8f578d3b26d6a8251f26913df4228f24e457d9a48f0e8b0db158ad5310672f3c5f5080f1dbc2e498c627a78b7f9e2ab5214b9c91f23cafcf9b64c28efb4bfa9780e05b3d04eb2ebad462b2822c9444e2bb04c22ad6a5f288209de79835baca6e9180303e4f4ee958d7bda67b30382cfa073711adf1c2af270353aa6930a980972560082b1e687b8197eb91033d45040cd501c76749ced1d76147f2b84aa8d31f855ff66289f95ecab623fcf5a780d440b011c81ed838d76d4328257790fe953f07d3358741b7e3dc0013aa88b934832b6c9e89d44430fa143d36b97a2d25c018f92ff8bbfec60ccdb4e544e301aa1205049fe71d7ccab450d6646bc8e091ad4c8e239a13671eb82a1f2ee07505b463007c49804433a17c88bc4324c8aa71d60d85d5a323df028b4a4f0a627b8d393b8fb9329e97eb310ce49b476eee1cf9d3633c38001e6d61b2ee3ee9e307b09eb17b145f8e465a0f4996df5f6193e337233b31f5092b503f5555f93c527d9c281a911d1b5fe0fe0b90a3546ef44a04633da1bf4a36a4a68adb65caad8c8b9d5b29d1d6733361d8b0c335a624507c1a0cc5f499f56621d7c6262ddcc87751f47c1a28fcd1cddae7a98b1913267079e909eb49af2c2929b9cbc413ec759b2b2827b9d35cb3136688da9f0dcaeea55e7b589bd9dfa3a7df3676040787d18d93e0d2aa220b1d843a3566524778acdc1f51ba7dcf6874d727bfe48ba62ad6f3e8df508d4183a31cb90992d709093aa28ac14c3b9cc4d063868b913ef5bf695ad1c3545c2085c8867128f2b7dfd8aa69c77a900a7bdd451438378dbe2b3a6449547b57b4c671d7284ed135aaa303375dec75ead21097d138d34be36e063215c048ba1822d7e3f55b42c68f02de0a636943189ef9cc68f6394749d5d7ea153527e569a854eea7b5ff205cd0f5d4d9837290ab0597941424fbc5cf9ff6b6ef7a5",
    "bdd6a51b4f0d5488c769895f322b68ce794cff203f4bc387b773a642d68ebfbc5ae2f7881d76c6dadae245772e93b33b5ece69ad57440b9d664a08bec61a9f1a252a7e5ba39c9ddbd417cb801baec958f8adf061cd280bfe094f017725d90c57bfcc0dda213552376ad2db7709784df0fac2ff51cbcc6506f8dc4731c806dd6a861abd16b218724877dc53ae8256eebebbe85657f979b5c85b781077f2c2fb8d06a3f1b63bf39d7976db900f8b12134e271e78da6195a705b77df44c99bff55b9315f18bf85d57e3ccc3eb3b5fd5f4939d6554711ca4104d760f162d2f8f3022a7beea9121fb2a259518c3578d45b5f82a5ad3eb283c18d9b2c96131ef4ae44ac642d37d715926706a4c353685ba3cc625d37ae33475041b8ee691846364dac6c2c012203f24baf9d17002f65e8cf65e61ec6a22edd912b222aaa473bd653a7c293b43abbfd1566ee3a98bdd75c27111073d61e9a76718ab8f52c33fa41f88c82afe34225c6e1508af604194d3f5088b4bff7352888aff91400ee6b219bf4c91a7a7a421dbd592fe356ff4bafa5e1d403fa1312216016d05714cfac68fcc504d2184041e11fb311d0021e3230d909fdf23f77ff2ba76817ebb9a009e2b4e2f21ad262631d442cddc53fca4407ea7bd258bb9cb1f39a03788fe97127a977050e29bd17691049bab193e5830b36a839401d5578946eb37839f081eb1c3c69f9e7cbc8bce7798df369c5c9274287c8e21aa93d57b06707c46549e2e2e4a0780ac340a01bb6a54ae1e6e1dcddbd2c7e3dbb2bb521128f07d560a30f22d02b0432ff581e25995d17395b196da502ef941d1a92fa13b3f1985b3900401ce94ffae6df70fe0937d377636799d7b1852754856ae76c3e358eacc9d087e1a5281d10b08f59dd289a7ca240e7c72246989470b7d5b04de8eec566b6c909a1b4f21d92f9297d3dad175b96f33593bca6902528ab6494c323c3336089de5369318b5efec77c57852c650a008175768361930805f557079a7de2e185f52e08a62ec8b24bdb7b2c254a4d3b4466134234a0efea28d86bc15b51e32ec96bfeb5564c2eaa9b1a2f0d9fc2668a2dd7287d5fb596733c15a05a3b06c1701688a7d4af9f7dfe8e45b02e558acc8f7dc5273d45bb2b700d6d54769590fd7e9046de9b6e6a4fb352eb41c248feb999e61aab51cc1a7b7fda707cfa1191b1f28c3342672786fb5e572691956c01387906c7493498195fd91eb75dcae5f9f9b955a760d02b23ab3727cd1c75dead10b5c7e38ebb20598125d1503acfce7153b2634d4928f717d210da582049c50d8176ae131dd94e09f46a5b1fee862e76450fad90c0b7edbae7c292b6b6cf2968c8be6864e03a6a5e5d517216b411fc0d80c02e0c1ef369e4d6ddedf9535689ecab8fdea52bc6362885ade343b98c52c04ff710f313a3f802fc6bcd1917",
    "10506b746d0a1b2d01ee76cac7c1c355c44c7c495b447846b6296404d8906a6df845b06541c5d0ef7a34f6e15a41284124b444bb243e0e21f09722c4d5a44aa7a67c0c3240f61536f867b9ed4a34a5e3d03e278b2d84ff83593232884bc1deef1361c40cd2d1c49017319ad5b2e46179641c63e867fd86e52420cf4ee158b26048c9f3ba02f9f72bfbd8c9a89ba4863b1996138b48ca76440b0310048bd23ab3931626676814a27ff2b8822e254ace4387fc61faa601747334c8b6b2af88e7c1196380e217ca1c8380ea87b008a7c91eea9c721041d7261cff26b0b6fa35088d1dc3243e3dd3e48cdf6e7b9ed5f1fccbaaafa265eed7ece487",
)
CHUNKS = [int(h, 16) for h in _CHUNK_HEX]
# Primes up to 1000, for trial-dividing the small gcd leftovers.
SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997)


def is_prime(n):
    """Deterministic Miller-Rabin for n < 2^62 (tiered base sets)."""
    if n < 2:
        return False
    if n < 4759123141:
        bases = (2, 7, 61)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    elif n < 3474749660383:
        bases = (2, 3, 5, 7, 11, 13)
    elif n < 341550071728321:
        bases = (2, 3, 5, 7, 11, 13, 17)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n, c=1):
    """A proper divisor of composite n, via Pollard-Brent."""
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        x = ys = 0
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = 128 if r - k > 128 else r - k
                i = lim
                while i >= 16:
                    for _ in range(16):
                        y = (y * y + c) % n
                        q *= x - y
                    q %= n
                    i -= 16
                while i:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i -= 1
                g = gcd(q, n)
                k += 128
            r <<= 1
            if r > 1 << 24:  # pathological polynomial; restart
                g = n
                break
        if g == n:
            # Backtrack one step at a time to isolate the factor.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def batch_rho(ms):
    """Proper divisors of each composite in ms (len >= 2).

    One Brent walk modulo M = product(ms): y mod M reduces to the
    walk's value modulo each m, so a single walk advances all of
    them.  When gcd(q, M) > 1, gcd(q, m) shows which have split;
    split numbers drop out and M shrinks to the rest.
    """
    res = [None] * len(ms)
    remaining = list(range(len(ms)))
    M = 1
    for m in ms:
        M *= m
    c = 1
    y = 2
    r = 1
    q = 1
    while remaining:
        x = y
        for _ in range(r):
            y = (y * y + c) % M
        k = 0
        while k < r and remaining:
            ys = y
            lim = 128 if r - k > 128 else r - k
            for _ in range(lim):
                y = (y * y + c) % M
                q = q * (x - y) % M
            k += 128
            if gcd(q, M) > 1:
                still = []
                for i in remaining:
                    gi = gcd(q, ms[i])
                    if gi == 1:
                        still.append(i)
                    elif gi < ms[i]:
                        res[i] = gi
                    else:
                        # Both factors entered q in this block (or the
                        # walk met itself mod ms[i]): backtrack this
                        # number's own walk through the block.
                        yy = ys % ms[i]
                        xx = x % ms[i]
                        g = 1
                        for _ in range(lim + 2):
                            yy = (yy * yy + c) % ms[i]
                            g = gcd(xx - yy, ms[i])
                            if g > 1:
                                break
                        res[i] = g if 1 < g < ms[i] else rho(ms[i], c + 1)
                remaining = still
                if remaining:
                    M = 1
                    for i in remaining:
                        M *= ms[i]
                    y %= M
                    x %= M
                    q = 1
        r <<= 1
        if r > 1 << 24:
            for i in remaining:
                res[i] = rho(ms[i], c + 1)
            break
    return res


def trial_factor(m, out):
    """Factor m (<= 10^6 here) by trial division with SMALL_PRIMES."""
    for p in SMALL_PRIMES:
        if p * p > m:
            break
        while m % p == 0:
            out.append(p)
            m //= p
    if m > 1:
        out.append(m)


def factor_many(nums):
    """Sorted prime factors (with multiplicity) for each n in nums."""
    # Per number: [output list, stack of (value, mode)] where mode is
    # 0 = full pipeline, 1 = no factor <= 30000 (skip chunk scan),
    # 2 = known composite with factors <= 30000 (skip both scans).
    states = [[[], [(n, 0)]] for n in nums]
    while True:
        pending = []  # (state index, composite needing rho)
        for idx, (out, stack) in enumerate(states):
            while stack:
                m, mode = stack.pop()
                if m == 1:
                    continue
                if mode == 0:
                    g = 1
                    for chunk in CHUNKS:
                        gg = gcd(m, chunk)
                        if gg > 1:
                            g = gg
                            break
                    if g > 1:
                        if g == m:
                            # Squarefree, every prime factor <= 30000
                            # (or m itself is a prime <= 30000).
                            if m <= 1000000:
                                trial_factor(m, out)
                            else:
                                stack.append((m, 2))
                            continue
                        cnt = 0
                        while m % g == 0:
                            m //= g
                            cnt += 1
                        if g <= 1000000:
                            gf = []
                            trial_factor(g, gf)
                            out.extend(gf * cnt)
                        else:
                            stack.extend([(g, 2)] * cnt)
                        stack.append((m, 0))
                        continue
                    mode = 1
                if mode == 1 and is_prime(m):
                    out.append(m)
                    continue
                s = isqrt(m)
                if s * s == m:
                    stack.append((s, 0))
                    stack.append((s, 0))
                    continue
                r = round(m ** (1.0 / 3.0))
                while (r + 1) ** 3 <= m:
                    r += 1
                while r ** 3 > m:
                    r -= 1
                if r > 1 and r * r * r == m:
                    stack.append((r, 0))
                    stack.append((r, 0))
                    stack.append((r, 0))
                    continue
                # A few Fermat steps: catches close factor pairs
                # (like the brief's 1000000007 x 1000000009) at once.
                a = s + 1
                b2 = a * a - m
                for _ in range(32):
                    b = isqrt(b2)
                    if b * b == b2 and a > b + 1:
                        stack.append((a - b, 1))
                        stack.append((a + b, 1))
                        break
                    b2 += 2 * a + 1
                    a += 1
                else:
                    pending.append((idx, m))
        if not pending:
            break
        # Split the pending composites, batched 8 at a time.
        for start in range(0, len(pending), 8):
            group = pending[start:start + 8]
            if len(group) == 1:
                divisors = [rho(group[0][1])]
            else:
                divisors = batch_rho([m for _, m in group])
            for (idx, m), d in zip(group, divisors):
                states[idx][1].append((d, 1))
                states[idx][1].append((m // d, 1))
    result = []
    for out, _ in states:
        out.sort()
        result.append(out)
    return result


def factor(n):
    return factor_many([n])[0]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read().split()
        nums = [int(tok) for tok in data[1:]]
        distinct = list(dict.fromkeys(nums))
        factored = factor_many(distinct)
        cache = {x: " ".join(map(str, f))
                 for x, f in zip(distinct, factored)}
        lines = [cache[x] for x in nums]
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w") as fh:
            fh.write("\n".join(lines) + "\n")
    else:
        # Local fallback: read N then N integers from stdin, print.
        import sys
        data = sys.stdin.buffer.read().split()
        if data:
            nums = [int(tok) for tok in data[1:]]
            sys.stdout.write(
                "\n".join(" ".join(map(str, f))
                          for f in factor_many(nums)) + "\n"
            )


if __name__ == "__main__":
    main()
