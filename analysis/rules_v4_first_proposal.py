# Shared fragments (Java regex; also valid Python re). "Clause" = no sentence/clause break.
_C = r"[^.!?;]"
_AMT = (r"(?:(?:\$|€|£) ?\d+(?:[.,]\d{1,2})?|\b\d+(?:[.,]\d{1,2})? ?(?:\$|€|£|euros?|dollars?|dollers?|bucks|usd)(?!\w)"
        r"|\bhundreds of (?:dollars|dollers|euros|bucks))")
_BAD = (r"(?:unfinished|broken|buggy|bugged|incomplete|half[- ]?baked|beta|alpha|early access|unplayable|dead|empty"
        r"|lazy|garbage|trash|mess|scam|demo|joke)")
_FAIL = (r"(?:won'?t|wont|will not|doesn'?t|does not|didn'?t|did not|wouldn'?t|would not|can'?t|cannot|can not"
         r"|unable to|not able to|fails? to|failed to|refuses? to)")
_END = (r"(?=(?: (?:at all|anymore|any more|for me|on my (?:pc|computer|laptop|machine|system)"
        r"|after (?:the |an? )?(?:update|patch)|since (?:the )?(?:update|patch)|properly|correctly|most days"
        r"|half the time|at times|sometimes|often|every time|most of the time))*\s*(?:[.!?,;:)]|$| and\b| but\b| so\b| even\b| or\b))")
_GAME = r"(?:the game|this game|the client|the launcher|the app|it)"
_MATCH = r"(?:match|matches|round|lobby|queue)"
_ERR = r"(?<!no )(?<!without )(?<!without any )(?<!zero )\b(?:error ?codes?|errors?|error messages?)\b"
_DEVICE = (r"(?:my |the |a |your )?(?:controller|gamepad|game ?pad|headset|headphones|mic|microphone|bluetooth|keyboard"
           r"|mouse|wifi|wi-fi|router|modem|vpn|account)")
_FAILR = (r"(?:can'?t|cannot|can not|couldn'?t|could not|unable to|not able to|fails? to|failed to"
          r"|won'?t let (?:me|you|us)|doesn'?t let (?:me|you|us)|never lets? (?:me|you|us)|no (?:option|way|button) to)")
_SESSION = r"(?:the |my |a |your |our )?(?:game|match|matches|server|servers|lobby|session|squad|party|team|ranked|raid|strike|round|mission)"

RULES: dict[str, list[tuple[str, str, bool]]] = {
    "crash": [
        ("crash_word", r"\bcrash(es|ed|ing|y)?\b", True),                                        # v2
        ("crash_desktop", r"\bctd\b|\bbsod\b|\bblue ?screens?\b|\bfatal error\b", True),          # v2
        ("crash_freeze", r"\bfreez(e|es|ing)\b|\bfroze\b|\bnot responding\b", True),              # v2
        ("crash_launch",
         rf"\b{_FAIL} (?:even )?(?:launch|boot)\b"
         rf"|\b{_FAIL} (?:even )?(?:open|start|load)(?! up (?:a |an |the )?{_MATCH})(?: up)? {_GAME}\b"
         rf"|\b{_FAIL} (?:even )?(?:open|start(?: up)?|load(?: up)?){_END}"
         rf"|\b(?:the game|this game|it|game) {_FAIL} (?:even )?run\b{_END}"
         r"|\b(?:can'?t|cannot|can not|unable to) get (?:the game|it) to (?:load|launch|start|open|run)\b"
         rf"|\b(?:won'?t|doesn'?t|does not|didn'?t|wouldn'?t|will not) let me (?:even )?(?:open|launch|start|boot|load) {_GAME}\b"
         rf"|\b(?:won'?t|doesn'?t|does not|didn'?t|wouldn'?t|will not) let me (?:even )?(?:launch|boot){_END}"
         r"|\b(?:launch|lauch|luanch|startup|start-up) (?:issues?|problems?|errors?|failures?)\b", False),
        ("crash_error",
         rf"{_ERR}{_C}{{0,40}}?\b(?:prevents?|preventing|prevented|stops?|stopping|stopped|keeps? me from|kept me from"
         rf"|won'?t let me|wont let me|doesn'?t let me|blocks?|blocking)\b{_C}{{0,25}}?\b(?:launch\w*|start\w*|open\w*|load\w*"
         r"|boot\w*|running|playing|play)\b"
         rf"|{_ERR}{_C}{{0,20}}?\b(?:on|at|when|while|during|after|before) (?:the )?(?:launch|launching|start ?up|startup|boot"
         r"|booting|starting (?:the game|it|up)|opening (?:the game|it))\b"
         rf"|\b(?:can'?t|cannot|unable to|won'?t|doesn'?t)\b{_C}{{0,20}}?\b(?:launch|start|open|boot)\b{_C}{{0,40}}?{_ERR}"
         rf"|\b(?:update|install(?:ation)?|launcher|patch) (?:errors?|failures?|failed|fails)\b{_C}{{0,40}}?\b(?:can'?t|cannot"
         r"|couldn'?t|unable to|not (?:been )?able to|won'?t let me|wont let me|doesn'?t let me) (?:even )?(?:play|launch|start|open|get in)\b"
         r"|(?<!no )(?<!without )\b(?:directx|dx\d+|dxgi|dxgl|d3d\w*)[ _](?:errors?|crash\w*|device (?:hung|removed|lost))\b"
         r"|\bdxgi[_ ]error\w*|\bdevice[_ ](?:hung|removed)\b", False),
    ],
    "performance": [
        ("perf_fps", r"\b\d+ ?fps\b"                                                                # v2 (legacy risk: positive fps)
                     r"|\bfps ?(drops?|dips?|dropping|dropped|issues?|problems?|tanks?|tanking|spikes?|loss|lag"
                     r"|stutter\w*|counter|cap(ped)?|goes|went|keeps|falls?|fell)\b"
                     r"|\bfps is (so |really |very )?(bad|low|terrible|horrible|awful|unstable|trash|garbage|shit)\b"
                     r"|\b(low|bad|terrible|horrible|awful|poor|unstable|inconsistent|choppy|lower|less|lose|losing"
                     r"|lost|tanking|drops?|dropping|dips?|max|stable|decent|high|my) fps\b"
                     r"|\bframe ?rates?\b|\bframes? per second\b|\bframe ?drops?\b|\bdropped frames\b", True),
        ("perf_stutter", r"\b(micro ?)?stutter(s|ing|y)?\b|\binput lag\b", True),                    # v2
        ("perf_optimization",
         r"\bun-?optimi[sz]ed\b"
         r"|\b(?:poorly|badly|horribly|terribly|awfully|not|isn'?t|wasn'?t|never|barely|hardly|zero|no|bad|poor|terrible"
         r"|horrible|awful|lack of|lacks?|lacking|non-?existent|minimal) optimi[sz](?:ed|ation)\b"
         r"|\boptimi[sz]ation (?:is |was |are )?(?:so |really |very |just |still |completely )?(?:bad|poor|terrible|horrible"
         r"|awful|garbage|trash|shit|crap|non-?existent|lacking|a joke|a mess|abysmal|atrocious|lazy|missing)\b"
         r"|\b(?:needs?|could use|requires?) (?:more |better |some |serious |a lot of |major )?optimi[sz]ation\b"
         r"|\b(?:please|pls|plz|need to|needs to|should|have to|has to|learn to|start to|try to) (?:actually |properly |better )?optimi[sz]e\b"
         rf"|\boptimi[sz]e (?:the game|this game|your game|it|for (?:pc|pcs|console|consoles|low[- ]end(?: pcs?)?|amd|nvidia"
         rf"|steam deck))\b{_C}{{0,15}}?\b(?:pls|plz|please)\b"
         r"|(?:^|[.!?;,] )optimi[sz]e (?:the|this|your) game\b", False),
        ("perf_bad", r"\b(bad|poor|terrible|horrible|awful|worse|worst|garbage|trash|abysmal) performance\b"
                     r"|\bperformance (issues?|problems?)\b"
                     r"|(?<!never )(?<!not )(?<!rarely )(?<!hardly )\bruns (like )?(bad|garbage|trash|shit|crap|terribl[ey]"
                     r"|horribl[ey]|awful|badly|poorly)\b|\bslideshow\b", False),
        ("perf_loading", r"\b(long|slow|endless|infinite|insane) load(ing)?( times?| screens?)?\b"
                         r"|(?<!not a )(?<!not an )(?<!isn't a )(?<!isnt a )(?<!no )(?<!never a )\bloading simulator\b"
                         r"|\bstuck (on|at|in) (the |a )?loading\b"
                         r"|\bload(ing)? times? (is|are) (so |really |very )?(long|slow|terrible|horrible|awful)\b", False),
        ("perf_resources", r"\bmemory leaks?\b|\b(high|100%) (cpu|gpu|ram|memory|vram)( usage)?\b"   # v2
                           r"|\boverheat(s|ing)?\b", False),
    ],
    "match_server": [
        ("server_matchmaking",
         r"\bma(t?ch|tc) ?making\b|\bsbmm\b|\bskill[- ]based match"
         rf"|\bmatch(?:es|ed|ing)? (?:you|me|us|them)(?: up)? (?:with|against)\b{_C}{{0,40}}?\b(?:(?:far|way|much) )?(?:higher"
         r"|better|above|stronger|tryhards?|sweats?|sweaty|pros?|predators?|masters?|veterans?|smurfs?|premades?|full stacks?"
         r"|level \d{3,}|(?:higher|better)[- ](?:ranked|skilled|level))\b"
         rf"|\b(?:doesn'?t|does not|don'?t|do not|never|won'?t|can'?t|cannot) match(?:es)? (?:you|me|us)(?: up)? with\b{_C}{{0,25}}?"
         rf"\b(?:same|similar|equal|equally)\b{_C}{{0,15}}?\b(?:level|rank|skill\w*)\b", False),
        ("server_queue", r"\bqueue(s|d)?\b|\bqueue times?\b|\bqueuing\b"                              # v2
                         r"|\b(can'?t|cannot|unable to) (find|get into) (a )?(match|game|lobby)\b", False),
        ("server_match_start",
         r"\b(?:can'?t|cannot|can not|unable to|fails? to|failed to|won'?t let (?:me|us)|doesn'?t let (?:me|us)) (?:even )?start"
         r"(?: up)? (?:a |an |any |the |another |my )?(?:match|matches|round|lobby|ranked (?:match|game))\b", False),
        ("server_disconnect", r"\bdisconn?ect(s|ed|ing|ions?)?\b|\bdc(s|'?d|ed)?\b|\blost connection\b"        # r3
                              r"|\bconnection (issues?|problems?|errors?)\b"
                              r"|\bkick(s|ed|ing)? (me |us |you )?(from|out of) (the |a )?(match|game|server|lobby)\b", True),
        # Reconnect counts only as a failure or a forced loop in a game/match/server context, never a device.
        ("server_reconnect",
         rf"\b{_FAILR} re-?connect\b(?! {_DEVICE})(?: (?:to|into|back to|back into))? {_SESSION}\b"
         rf"|\b(?:disconnect\w*|dc'?d|kicked|lost connection|crash\w*)\b{_C}{{0,60}}?\b{_FAILR} re-?connect\b(?! {_DEVICE})"
         r"|\bre-?connect(?:ion|ing)? (?:fails?|failed|failing|errors?|issues?|problems?|loops?)\b"
         rf"|\b(?:keeps?|kept|have to|had to|forced to|constantly|always) re-?connect\w*\b(?! {_DEVICE}){_C}{{0,20}}?"
         rf"\b(?:to|in|into|during|mid|every)\b{_C}{{0,10}}?{_SESSION}\b", False),
        ("server_quality", r"\bservers?\b|\bnetcode\b|\btick ?rate\b|\bhit ?reg(istration)?\b", False),     # v2
        ("server_lag", r"(?<!input )\blag(s|gy|ging|ged)?\b|\bdesync\w*|\brubber ?band\w*"                     # v2
                       r"|\bhigh ping\b|\bpacket loss\b|\blatency\b", True),
    ],
    "monetization": [
        ("money_mtx", r"\bmicro ?-?transactions?\b|\bmtx\b|\bloot ?box(es)?\b|\bgacha\b", True),               # v2
        ("money_p2w", r"\bpay(ing)? ?(2|to) ?(win|progress)\b|\bp2w\b", True),                                # v2
        ("money_greed", r"\b(cash|money) ?grab\w*|\bcash ?cow\b|\bgreed(y|iness)?\b"
                        r"|(?<!not )(?<!never )(?<!isn't )(?<!isnt )(?<!doesn't )(?<!doesnt )(?<!don't )(?<!dont )(?<!no )"
                        r"\bmilk(s|ing|ed)? (the |your )?(players|community|customers|money|fans|us|wallets?)\b", False),
        # An amount counts only with a complaint in the same clause: waste, broken product, regret, extra charges.
        ("money_price",
         r"\bover-?priced\b|\bto+ expensive\b|\bnot worth (the )?(price|money|\$)|\bnot worth (a|one) (penny|cent|dime|dollar|buck)\b"
         rf"|\bwaste of {_AMT}"
         rf"|\b(?:paid|pay|paying|spent|spend|spending|cost|costs|costing|charg(?:e|es|ed|ing))\b{_C}{{0,25}}?{_AMT}{_C}{{0,30}}?"
         rf"\b(?:for|on) (?:a|an|the|this|that|such|some)\b{_C}{{0,15}}?\b{_BAD}"
         rf"|{_AMT}{_C}{{0,10}}?\bfor (?:a|an|this|that|such)\b{_C}{{0,10}}?\b{_BAD}"
         rf"|{_AMT}{_C}{{0,40}}?\b(?:wasted|regret\w*|refund\w*|rip-?off|scam|not worth|too much|over-?priced|for nothing)\b"
         rf"|\b(?:wasted|regret\w*|rip-?off|scam)\b{_C}{{0,30}}?{_AMT}"
         rf"|\b(?:charg(?:e|es|ed|ing)|ask(?:s|ed|ing)?) (?:you |us |players )?(?:an? )?(?:extra|additional|another|more) {_AMT}"
         rf"|{_AMT}[- ]game\b{_C}{{0,25}}?\b(?:{_BAD}|with no content|without content)"
         rf"|\b(?:aaa|triple[- ]?a|full)[- ](?:game )?price[sd]?\b{_C}{{0,20}}?\b(?:for|on)\b{_C}{{0,15}}?\b{_BAD}"
         rf"|\b{_BAD}\b{_C}{{0,25}}?\b(?:at|for) (?:a |the )?(?:aaa|triple[- ]?a|full)[- ](?:game )?price"
         r"|\$ ?\d+ (for (a|one) )?(skins?|bundles?|cosmetics?|battle ?pass)\b"                               # v2 (legacy)
         r"|\b(skins?|bundles?|cosmetics?) (cost|costs|for) (\$|€|£)? ?\d+", False),                         # v2 (legacy)
        ("money_store", r"\bbattle ?pass(es)?\b|\b(fifa|apex|r6) (points|coins|credits)\b|\bpack (odds|weight)\b"    # v2
                        r"|\b(paywall|pay ?wall)(ed|s)?\b", True),
        ("money_premium_pass",
         rf"\bpremium pass(?:es)?\b{_C}{{0,40}}?\b(?:vanished|disappeared|missing|gone|lost|removed|not (?:working|received"
         r"|showing|unlocked)|didn'?t (?:work|unlock|show up|arrive)|never (?:arrived|unlocked|showed up)|scam|rip-?off|over-?priced"
         r"|too expensive|a waste|worthless|useless|pay(?:-| )to(?:-| )win|p2w|not worth)\b"
         rf"|\b(?:paid|bought|purchased|spent)\b{_C}{{0,25}}?\bpremium pass(?:es)?\b{_C}{{0,30}}?\b(?:but|and|yet)\b{_C}{{0,25}}?"
         r"\b(?:no|not|never|didn'?t|nothing|missing|gone|vanished|lost)\b", False),
        # Content behind a purchase: a restriction tied to buying, never "without buying" on its own.
        ("money_paywall",
         r"\b(?:can'?t|cannot|can not|unable to|not able to|won'?t let (?:you|me|us)|doesn'?t let (?:you|me|us)|no way to) (?:even )?"
         rf"(?:play|access|use|unlock|continue|progress|finish|complete|join|enter|get|do|try|experience)\b{_C}{{0,40}}?"
         r"\bwithout (?:buying|paying|purchasing|spending|having to (?:buy|pay))\b"
         rf"|\b(?:have|has|need|needs|forced|force|forces|got) to (?:buy|pay|purchase|spend)\b{_C}{{0,30}}?\b(?:to|before you can"
         r"|in order to) (?:play|access|unlock|continue|progress|finish|join|enter|use|get|do)\b"
         r"|\bpay through the nose\b"
         r"|(?<!nothing is )(?<!nothing was )(?<!nothing's )(?<!nothing )(?<!not )(?<!isn't )(?<!isnt )(?<!aren't )(?<!arent )(?<!never )"
         r"\blocked behind (?:a |the )?(?:pay ?wall|dlcs?|expansions?|purchases?|season pass(?:es)?|premium|paid content"
         r"|microtransactions?|money)\b"
         r"|\b(?:most|all|half|the rest|much)(?: of)?(?: the)? (?:content|missions?|maps?|raids?|modes?|campaigns?|activities"
         rf"|stor(?:y|ies)|weapons?|characters?|heroes)\b{_C}{{0,15}}?\b(?:is|are) (?:now |only )?(?:paid |locked |behind )?"
         r"(?:dlcs?|paid|paywalled|premium|behind (?:a )?pay ?wall)\b", False),
    ],
}
