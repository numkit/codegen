// apps/numkit_codegen/main.cpp — thin pure-keel CLI wrapper.

#include <numkit/codegen/driver.hpp>

#include <keel/array.h>
#include <keel/ref.h>

int main(int argc, char **argv)
{
    const keel::StringRef prog = (argc >= 1 && argv[0]) ? keel::StringRef(argv[0])
                                                        : keel::StringRef("numkit_codegen");
    keel::Array<keel::StringRef> args;
    for (keel::i32 i = 1; i < argc; ++i) {
        if (argv[i]) args.push_back(keel::StringRef(argv[i]));
    }
    return numkit::codegen::driver::runCodegenCli(prog, args.as_ref(), /*defaultBuild=*/false);
}
